// Brick Forge Lab — suivi d'entraînement RunPod (design natif du Lab : papier/encre, Space Grotesk, --accent).
"use strict";

(function () {
  const RP = {
    selected: null,
    userPicked: false,
    useEma: true,
    timer: null,
    inFlight: false,
    rawLog: "",
    mounted: false,
  };

  function fmtDur(sec) {
    if (!sec || sec <= 0) return "0m";
    sec = Math.round(sec);
    const d = Math.floor(sec / 86400);
    const h = Math.floor((sec % 86400) / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    if (d > 0) return `${d}j ${h}h ${String(m).padStart(2, "0")}m`;
    if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
    if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`;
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

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function renderChart(svgId, tipId, seriesList, opts = {}) {
    const svg = document.getElementById(svgId);
    const tip = document.getElementById(tipId);
    if (!svg || !tip) return;
    const vb = (svg.getAttribute("viewBox") || "0 0 620 215").split(/\s+/).map(Number);
    const W = vb[2] || 620, H = vb[3] || 215, padL = 52, padR = 14, padT = 14, padB = 26;
    const cw = W - padL - padR, ch = H - padT - padB;

    const cLine = cssVar("--line", "#d9d5cc");
    const cMuted = cssVar("--muted", "#6c685f");
    const cPanel = cssVar("--panel", "#ffffff");
    const cFg = cssVar("--fg", "#22211e");

    const allPts = seriesList.flatMap((s) => s.pts || []).filter((p) => p && p.y != null && isFinite(p.y));
    if (!allPts.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${cMuted}" font-size="12.5">En attente de points…</text>`;
      return;
    }

    let minX = Math.min(...allPts.map((p) => p.x));
    let maxX = Math.max(...allPts.map((p) => p.x));
    if (minX === maxX) maxX = minX + 1;

    let minY = opts.minY != null ? opts.minY : Math.min(...allPts.map((p) => p.y));
    let maxY = opts.maxY != null ? opts.maxY : Math.max(...allPts.map((p) => p.y));
    if (opts.minY == null && opts.maxY == null) {
      const span = Math.max(maxY - minY, 1e-6);
      minY = Math.max(0, minY - span * 0.12);
      maxY = maxY + span * 0.12;
    }
    if (minY === maxY) maxY = minY + 1;

    const sx = (x) => padL + ((x - minX) / (maxX - minX)) * cw;
    const sy = (y) => padT + (1 - (y - minY) / (maxY - minY)) * ch;

    let html = "";
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const yv = maxY - t * (maxY - minY);
      const yp = padT + t * ch;
      const lbl = opts.fmtY ? opts.fmtY(yv) : yv.toFixed(2);
      html += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="${cLine}" stroke-dasharray="3,3" stroke-opacity="0.75"/>`;
      html += `<text x="${padL - 8}" y="${yp + 3.5}" text-anchor="end" fill="${cMuted}" font-size="10" font-family="var(--font-mono)">${lbl}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const xv = Math.round(minX + t * (maxX - minX));
      const xp = padL + t * cw;
      html += `<text x="${xp}" y="${H - 7}" text-anchor="middle" fill="${cMuted}" font-size="10" font-family="var(--font-mono)">${xv}</text>`;
    }

    const refLines = opts.refLines || (opts.refLine ? [opts.refLine] : []);
    for (const rl of refLines) {
      const yr = sy(rl.y);
      if (yr >= padT && yr <= padT + ch) {
        html += `<line x1="${padL}" y1="${yr}" x2="${W - padR}" y2="${yr}" stroke="${rl.color}" stroke-width="${rl.width || 1.2}" stroke-dasharray="${rl.dash || "5,4"}"/>`;
      }
    }

    for (const s of seriesList) {
      const pts = (s.pts || []).filter((p) => p.y != null && isFinite(p.y));
      if (!pts.length) continue;
      if (s.rawPts) {
        const rp = s.rawPts.filter((p) => p.y != null && isFinite(p.y));
        if (rp.length > 1) {
          const dRaw = rp.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
          html += `<path d="${dRaw}" fill="none" stroke="${s.color}" stroke-opacity="0.25" stroke-width="1.2"/>`;
        }
      }
      if (pts.length > 1) {
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        if (s.fill) {
          const area = `${d} L${sx(pts[pts.length - 1].x).toFixed(1)},${(padT + ch).toFixed(1)} L${sx(pts[0].x).toFixed(1)},${(padT + ch).toFixed(1)} Z`;
          html += `<path d="${area}" fill="${s.color}" fill-opacity="0.09"/>`;
        }
        html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.1}" stroke-linejoin="round" stroke-linecap="round"/>`;
      }
      if (s.dots) {
        for (const p of pts) {
          html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.6" fill="${s.color}" stroke="${cPanel}" stroke-width="1.5"/>`;
        }
      }
    }

    html += `<line class="xhair" x1="0" y1="${padT}" x2="0" y2="${padT + ch}" stroke="${cFg}" stroke-opacity="0.35" stroke-dasharray="3,3" style="display:none"/>`;
    html += `<g class="xdots" style="display:none"></g>`;
    svg.innerHTML = html;

    const xhair = svg.querySelector(".xhair");
    const xdots = svg.querySelector(".xdots");
    const primary = seriesList[0].pts || [];

    svg.onmousemove = (ev) => {
      if (!primary.length) return;
      const pt = svg.createSVGPoint();
      pt.x = ev.clientX;
      pt.y = ev.clientY;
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
      xhair.setAttribute("x1", cx);
      xhair.setAttribute("x2", cx);
      xhair.style.display = "block";

      let dotsHtml = "";
      const lines = [`step ${best.x}`];
      for (const s of seriesList) {
        const pts = s.pts || [];
        if (!pts.length) continue;
        let nb = pts[0], nd = Infinity;
        for (const p of pts) {
          const d = Math.abs(p.x - best.x);
          if (d < nd) { nd = d; nb = p; }
        }
        if (nd <= Math.max((maxX - minX) * 0.08, 25)) {
          dotsHtml += `<circle cx="${sx(nb.x)}" cy="${sy(nb.y)}" r="4.2" fill="${s.color}" stroke="${cPanel}" stroke-width="1.6"/>`;
          lines.push(opts.fmtTip ? opts.fmtTip(nb, s) : `${s.label} : ${nb.y.toFixed(4)}`);
        }
      }
      xdots.innerHTML = dotsHtml;
      xdots.style.display = "block";

      tip.innerHTML = lines.join("<br>");
      tip.style.display = "block";
      const px = (cx / W) * svg.clientWidth;
      const left = px + 14 + tip.offsetWidth > svg.clientWidth ? Math.max(8, px - tip.offsetWidth - 14) : px + 14;
      tip.style.left = `${left}px`;
      tip.style.top = `10px`;
    };
    svg.onmouseleave = () => {
      xhair.style.display = "none";
      xdots.style.display = "none";
      tip.style.display = "none";
    };
  }

  function applyLogFilter() {
    const inp = document.getElementById("rpLogFilter");
    const box = document.getElementById("rpLogBox");
    if (!box) return;
    const q = (inp ? inp.value : "").trim().toLowerCase();
    const lines = RP.rawLog.split("\n");
    const filtered = q ? lines.filter((l) => l.toLowerCase().includes(q)) : lines;
    box.textContent = filtered.join("\n") || "(aucune ligne)";
    box.scrollTop = box.scrollHeight;
  }

  function mountLayout() {
    const el = document.getElementById("page-runpod");
    if (!el || RP.mounted) return;
    el.innerHTML = `
      <div class="rp-wrap">
        <div class="rp-offline notice" id="rpOffline" hidden></div>

        <section class="rp-hero">
          <div class="rp-hero-top">
            <div class="rp-hero-left">
              <span class="status" id="rpStateChip">—</span>
              <h2 id="rpRunTitle">—</h2>
              <span class="rp-pct" id="rpPct">0,0 %</span>
            </div>
            <div class="rp-hero-meta" id="rpHeroMeta">—</div>
          </div>
          <div class="rp-track"><div class="rp-fill" id="rpBar" style="width:0%"></div></div>
        </section>

        <dl class="kpis rp-kpis">
          <div class="kpi"><dt>Val Loss · Confiance</dt><dd id="rpVal">—</dd><small id="rpValConf">en attente @ step 300</small></div>
          <div class="kpi"><dt>Token Accuracy</dt><dd id="rpAcc">—</dd><small id="rpAccSub">prochaine éval @ step 300</small></div>
          <div class="kpi"><dt>Généralisation</dt><dd id="rpGap">—</dd><small id="rpGapSub">écart Val − Train</small></div>
          <div class="kpi"><dt>Débit BF16</dt><dd id="rpTps">—</dd><small id="rpSpeedup">vs Mac Studio 154 tok/s</small></div>
          <div class="kpi">
            <dt>GPU · VRAM A100</dt><dd id="rpGpuVram">—</dd><small id="rpPower">—</small>
            <div class="rp-mini"><div id="rpBarVram" style="width:0%"></div></div>
          </div>
          <div class="kpi"><dt>Budget RunPod</dt><dd id="rpBal">—</dd><small id="rpCostSub">—</small></div>
        </dl>

        <h3 class="rp-sec">Qualité du modèle</h3>
        <div class="trf-grid2 rp-charts">
          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Train Loss &amp; Validation Loss</h3>
              <div class="trf-legend">
                <span><i style="background:var(--accent)"></i>Train</span>
                <span><i style="background:var(--ok)"></i>Val Loss</span>
              </div>
            </div>
            <p class="rp-note">Cross-entropy sur les tokens BrickNet (plus bas = mieux). Train EMA : <strong id="rpTrainInline">—</strong>.</p>
            <div class="rp-svg-wrap">
              <svg class="rp-chart" id="rpChartLoss" viewBox="0 0 620 215"></svg>
              <div class="rp-tip" id="rpTipLoss"></div>
            </div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Validation Token Accuracy (%)</h3>
              <div class="trf-legend" id="rpAccLegend">
                <span><i style="background:var(--ok)"></i>Val Acc (%)</span>
              </div>
            </div>
            <p class="rp-note">Tokens prédits exactement juste sur validation. <strong>~78 %</strong> = syntaxe mécanique (<code>|</code>, <code>stud</code>, <code>hole</code>) ; <strong>~22 %</strong> = vrais choix 3D (pièce, couleur, parent). <strong>85 % → 90 %</strong> divise les erreurs 3D par ~2.</p>
            <div class="rp-svg-wrap">
              <svg class="rp-chart" id="rpChartAcc" viewBox="0 0 620 215"></svg>
              <div class="rp-tip" id="rpTipAcc"></div>
            </div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Confiance moyenne sur le vrai token (%)</h3>
              <div class="trf-legend">
                <span><i style="background:var(--k-round)"></i>Confiance = exp(−val_loss)</span>
              </div>
            </div>
            <p class="rp-note">Probabilité moyenne accordée au vrai token humain sur validation (<strong>100 %</strong> = certitude parfaite, <strong>50 %</strong> = hésitation entre 2 choix). Perplexité affichée au survol.</p>
            <div class="rp-svg-wrap">
              <svg class="rp-chart" id="rpChartConf" viewBox="0 0 620 215"></svg>
              <div class="rp-tip" id="rpTipConf"></div>
            </div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Overfitting &amp; Vitesse de progrès</h3>
              <div class="trf-legend">
                <span><i style="background:var(--bad)"></i>Écart Val − Train</span>
                <span><i style="background:var(--ok)"></i>Gain (−Δ val_loss)</span>
              </div>
            </div>
            <p class="rp-note"><strong>Rouge proche de 0</strong> (&lt; +0,06) = généralise sainement. <strong>Vert &gt; 0</strong> = progresse encore entre chaque éval (approche de 0 = plateau).</p>
            <div class="rp-svg-wrap">
              <svg class="rp-chart" id="rpChartHealth" viewBox="0 0 620 215"></svg>
              <div class="rp-tip" id="rpTipHealth"></div>
            </div>
          </section>
        </div>

        <h3 class="rp-sec">Audit 3D &amp; Erreurs physiques (hors syntaxe)</h3>
        <div class="trf-grid2 rp-audit-grid" id="rpAuditWrap" hidden>
          <section class="rp-card">
            <div class="rp-card-head">
              <h3 id="rp3dTitle">Précision des vrais choix 3D</h3>
              <span class="status ok" id="rp3dBadge">—</span>
            </div>
            <p class="rp-note">Sépare les vrais choix 3D (<strong>pièce</strong>, <strong>couleur</strong>, <strong>branchement parent/connecteur/yaw</strong>) de la syntaxe mécanique.</p>
            <div class="rp-bars" id="rp3dBars"></div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Erreurs 3D en génération libre</h3>
              <span class="status" id="rpGenBadge">—</span>
            </div>
            <p class="rp-note">Collisions physiques, erreurs de syntaxe et boucles interceptées lors de la construction réelle des 4 modèles témoins.</p>
            <div id="rpGenTable"></div>
          </section>
        </div>

        <section class="rp-card" id="rpGalCard" hidden>
          <div class="rp-card-head">
            <h3 id="rpGalTitle">Galerie visuelle BF16</h3>
            <span class="rp-note" style="margin:0">Cliquer pour agrandir</span>
          </div>
          <img id="rpGalImg" class="rp-gal-img" alt="Galerie témoin BF16" />
        </section>

        <h3 class="rp-sec">Machine &amp; Cadence</h3>
        <div class="rp-grid3">
          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Débit BF16 (tok/s)</h3>
              <div class="trf-legend">
                <span><i style="background:var(--k-curved)"></i>A100</span>
                <span><i style="background:var(--muted)"></i>Mac (154)</span>
              </div>
            </div>
            <div class="rp-svg-wrap">
              <svg class="rp-chart rp-chart-sm" id="rpChartTps" viewBox="0 0 620 190"></svg>
              <div class="rp-tip" id="rpTipTps"></div>
            </div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>VRAM Pic (Go / 80 Go)</h3>
              <div class="trf-legend">
                <span><i style="background:var(--k-slope)"></i>Pic</span>
                <span><i style="background:var(--bad)"></i>74 Go</span>
              </div>
            </div>
            <div class="rp-svg-wrap">
              <svg class="rp-chart rp-chart-sm" id="rpChartMem" viewBox="0 0 620 190"></svg>
              <div class="rp-tip" id="rpTipMem"></div>
            </div>
          </section>

          <section class="rp-card">
            <div class="rp-card-head">
              <h3>Learning Rate</h3>
              <div class="trf-legend">
                <span><i style="background:var(--warn)"></i>Cosine</span>
              </div>
            </div>
            <div class="rp-svg-wrap">
              <svg class="rp-chart rp-chart-sm" id="rpChartLr" viewBox="0 0 620 190"></svg>
              <div class="rp-tip" id="rpTipLr"></div>
            </div>
          </section>
        </div>

        <section class="rp-card">
          <div class="rp-card-head">
            <h3>Journal en direct · <code>/workspace/runs/pipeline.log</code></h3>
            <div class="rp-log-bar">
              <input id="rpLogFilter" class="runlabel" placeholder="Filtrer (step, VAL, OOM…)">
              <button class="btn small" id="rpCopyLog">Copier</button>
            </div>
          </div>
          <pre class="rp-log" id="rpLogBox">Chargement…</pre>
        </section>
      </div>
    `;
    document.getElementById("rpLogFilter").addEventListener("input", applyLogFilter);
    document.getElementById("rpCopyLog").addEventListener("click", () => {
      navigator.clipboard?.writeText(RP.rawLog);
    });
    RP.mounted = true;
  }

  async function refreshRunpod() {
    if (S.tab !== "runpod") return;
    if (RP.inFlight) return;
    RP.inFlight = true;
    clearTimeout(RP.timer);
    try {
      const rRuns = await api("/api/runpod/runs");
      const off = document.getElementById("rpOffline");
      if (rRuns.offline) {
        if (off) {
          off.hidden = false;
          off.textContent = "Tunnel RunPod hors ligne (" + (rRuns.error || "port 8766 inaccessible") + "). Vérifie que le pod tourne.";
        }
        return;
      }
      if (off) off.hidden = true;
      const runs = rRuns.runs || [];
      const sel = document.getElementById("rpRunSelect");
      const activeRun = runs.find((r) => r.state === "running");
      if (runs.length) {
        if (!RP.selected || (!RP.userPicked && activeRun && RP.selected !== activeRun.name)) {
          RP.selected = activeRun ? activeRun.name : runs[0].name;
        }
      }
      if (sel) {
        sel.innerHTML = runs.map((r) =>
          `<option value="${r.name}" ${r.name === RP.selected ? "selected" : ""}>${r.name} (${r.iter}/${r.target_iters})</option>`
        ).join("");
      }
      if (!RP.selected) return;

      const d = await api(`/api/runpod/run?name=${encodeURIComponent(RP.selected)}`);
      if (d.offline) return;

      const g = d.gpu || {};
      const b = d.billing || {};
      const acc = d.account || null;

      const sub = document.getElementById("rpHeadSub");
      if (sub) {
        sub.textContent = `${g.gpu_name || "A100"} · ${g.vram_total_gb || 80} Go VRAM · BF16 natif + Liger + fla · ${(g.disk_free_gb || 0).toFixed(0)} Go SSD libres · $${(b.cost_per_hr || 0).toFixed(2)}/h`;
      }

      const st = d.state || "idle";
      const chip = document.getElementById("rpStateChip");
      if (chip) {
        chip.textContent = st === "running" ? "en cours" : st === "completed" ? "terminé" : st;
        chip.className = "status " + (st === "running" ? "run" : st === "completed" ? "ok" : "");
      }

      const pct = d.target_iters > 0 ? Math.min(100, (d.iter / d.target_iters) * 100) : 0;
      document.getElementById("rpRunTitle").textContent = d.run_name;
      document.getElementById("rpPct").textContent = `${pct.toFixed(1).replace(".", ",")} %`;
      document.getElementById("rpBar").style.width = `${pct.toFixed(2)}%`;

      const lastTr = d.train_points && d.train_points.length ? d.train_points[d.train_points.length - 1] : null;
      const etaStr = lastTr && lastTr.eta_s && st === "running"
        ? `ETA ${fmtDur(lastTr.eta_s)} (${fmtFinish(lastTr.eta_s)})`
        : (st === "completed" ? "Terminé" : "—");
      const effB = (lastTr && lastTr.eff_batch) ? lastTr.eff_batch : 8;
      const exDone = (d.iter || 0) * effB;
      const exTot = (d.target_iters || 0) * effB;
      document.getElementById("rpHeroMeta").textContent =
        `step ${(d.iter || 0).toLocaleString("fr-FR")} / ${(d.target_iters || 0).toLocaleString("fr-FR")} (${exDone.toLocaleString("fr-FR")} / ${exTot.toLocaleString("fr-FR")} ex.) · écoulé ${fmtDur(lastTr?.elapsed_s || 0)} · ${etaStr}`;

      const trPts = d.train_points || [];
      const valPts = d.val_points || [];
      const losses = trPts.map((p) => p.loss);
      const lossesEma = ema(losses, 0.25);
      const curLoss = lastTr ? lastTr.loss : null;
      const curLossEma = lossesEma.length ? lossesEma[lossesEma.length - 1] : null;
      const lrTxt = lastTr?.lr != null ? ` · LR ${lastTr.lr.toExponential(1)}` : "";
      const trInline = document.getElementById("rpTrainInline");
      if (trInline) {
        trInline.textContent = curLossEma != null ? `${curLossEma.toFixed(4)} (brut ${curLoss.toFixed(4)}${lrTxt})` : "—";
      }

      // Helper : train_loss EMA la plus proche d'un step de validation
      const nearestTrainEma = (step) => {
        if (!trPts.length) return null;
        let bi = 0, bd = Infinity;
        for (let i = 0; i < trPts.length; i++) {
          const dist = Math.abs(trPts[i].iter - step);
          if (dist < bd) { bd = dist; bi = i; }
        }
        return lossesEma[bi] != null ? lossesEma[bi] : trPts[bi].loss;
      };

      const lastVal = valPts.length ? valPts[valPts.length - 1] : null;
      const prevVal = valPts.length >= 2 ? valPts[valPts.length - 2] : null;
      const lastDelta = (lastVal && prevVal) ? (lastVal.val_loss - prevVal.val_loss) : null;
      const lastConf = lastVal ? Math.exp(-lastVal.val_loss) * 100 : null;

      document.getElementById("rpVal").textContent = d.best_val_loss != null ? d.best_val_loss.toFixed(4) : "en attente";
      const deltaStr = lastDelta != null ? ` · Δ ${lastDelta >= 0 ? "+" : ""}${lastDelta.toFixed(4)}` : "";
      document.getElementById("rpValConf").textContent = lastConf != null
        ? `confiance ${lastConf.toFixed(1)} %${deltaStr}`
        : "en attente 1ʳᵉ éval";

      document.getElementById("rpAcc").textContent = d.best_val_acc != null
        ? `${(d.best_val_acc * 100).toFixed(2)} %`
        : "en attente";
      document.getElementById("rpAccSub").textContent = d.best_val_acc != null
        ? `err 3D ≈ ${(100 - d.best_val_acc * 100).toFixed(1)} % (${valPts.length} évals)`
        : "en attente 1ʳᵉ éval";

      // KPI Généralisation (Val - Train)
      const gapEl = document.getElementById("rpGap");
      const gapSubEl = document.getElementById("rpGapSub");
      if (lastVal) {
        const tNear = nearestTrainEma(lastVal.iter);
        const gap = tNear != null ? (lastVal.val_loss - tNear) : null;
        if (gap != null) {
          const tag = gap <= 0.03 ? "Sain ✓" : gap <= 0.06 ? "À surveiller" : "Overfitting ⚠";
          const cls = gap <= 0.03 ? "rp-ok" : gap <= 0.06 ? "rp-warn" : "rp-bad";
          gapEl.innerHTML = `<span class="${cls}">${gap >= 0 ? "+" : ""}${gap.toFixed(3)}</span>`;
          gapSubEl.textContent = `${tag} (Val − Train)`;
        }
      } else {
        gapEl.textContent = "—";
        gapSubEl.textContent = "écart Val − Train";
      }

      const curTps = lastTr?.tps;
      document.getElementById("rpTps").textContent = curTps != null ? `${Math.round(curTps).toLocaleString("fr-FR")} tok/s` : "—";
      document.getElementById("rpSpeedup").textContent = curTps != null
        ? `${(curTps / 154.0).toFixed(1)}× plus rapide que Mac Studio`
        : "vs Mac Studio 154 tok/s";

      const vPct = g.vram_total_gb > 0 ? (g.vram_used_gb / g.vram_total_gb) * 100 : 0;
      document.getElementById("rpGpuVram").textContent = `${Math.round(g.gpu_util_pct || 0)} % · ${(g.vram_used_gb || 0).toFixed(0)}/${(g.vram_total_gb || 80).toFixed(0)} Go`;
      document.getElementById("rpPower").textContent = `${g.power_w || 0} W · ${g.temp_c || 0} °C · pic ${(lastTr?.peak_gb || 0).toFixed(1)} Go`;
      document.getElementById("rpBarVram").style.width = `${Math.min(100, vPct)}%`;

      const balReal = acc && acc.balance_usd != null ? acc.balance_usd : b.balance_est_usd;
      document.getElementById("rpBal").textContent = `$${(balReal || 0).toFixed(2)}`;
      document.getElementById("rpCostSub").textContent =
        `dépensé ~$${(b.spent_usd || 0).toFixed(2)} · reste stage ~$${(b.stage_rem_usd || 0).toFixed(2)}`;

      // Courbes SVG aux couleurs exactes du thème Brick Forge Lab
      const cAccent = cssVar("--accent", "#c8501e");
      const cOk = cssVar("--ok", "#2f8a4a");
      const cBlue = cssVar("--k-curved", "#1f7ae0");
      const cSlope = cssVar("--k-slope", "#b04fd0");
      const cWarn = cssVar("--warn", "#c98a12");
      const cBad = cssVar("--bad", "#c0392b");
      const cMuted = cssVar("--muted", "#6c685f");
      const cRound = cssVar("--k-round", "#0aa5b5");

      const lossRaw = trPts.map((p) => ({ x: p.iter, y: p.loss }));
      const lossPlot = RP.useEma ? trPts.map((p, i) => ({ x: p.iter, y: lossesEma[i] })) : lossRaw;
      const valPlot = valPts.map((p) => ({ x: p.iter, y: p.val_loss, acc: p.val_acc }));

      renderChart("rpChartLoss", "rpTipLoss", [
        { label: "Train", color: cAccent, pts: lossPlot, rawPts: RP.useEma ? lossRaw : null, fill: true },
        { label: "Val", color: cOk, pts: valPlot, dots: true, width: 2.3 },
      ], {
        fmtY: (v) => v.toFixed(2),
        fmtTip: (p, s) => s.label === "Val" && p.acc != null
          ? `Val Loss : ${p.y.toFixed(4)} (${(p.acc * 100).toFixed(2)} %)`
          : `${s.label} : ${p.y.toFixed(4)}`,
      });

      const accPlot = valPts
        .filter((p) => p.val_acc != null)
        .map((p) => ({ x: p.iter, y: p.val_acc * 100, loss: p.val_loss }));
      const acc3dPlot = valPts
        .filter((p) => p.val_acc_3d != null)
        .map((p) => ({ x: p.iter, y: p.val_acc_3d * 100 }));
      const connPlot = valPts
        .filter((p) => p.val_acc_conn != null)
        .map((p) => ({ x: p.iter, y: p.val_acc_conn * 100 }));
      const accSeries = [
        { label: "Val Acc", color: cOk, pts: accPlot, dots: true, fill: !acc3dPlot.length, width: 2.3 },
      ];
      if (acc3dPlot.length) {
        accSeries.push({ label: "Choix 3D", color: cAccent, pts: acc3dPlot, dots: true, width: 2.2 });
      }
      if (connPlot.length) {
        accSeries.push({ label: "Branchement", color: cSlope, pts: connPlot, dots: true, width: 2.0 });
      }
      const accLeg = document.getElementById("rpAccLegend");
      if (accLeg) {
        accLeg.innerHTML = acc3dPlot.length
          ? `<span><i style="background:var(--ok)"></i>Global</span><span><i style="background:var(--accent)"></i>Choix 3D</span><span><i style="background:var(--k-slope)"></i>Branchement</span>`
          : `<span><i style="background:var(--ok)"></i>Val Acc (%)</span>`;
      }
      const allAccY = [...accPlot, ...acc3dPlot, ...connPlot].map((p) => p.y);
      const accMin = allAccY.length ? Math.max(50, Math.floor(Math.min(...allAccY) - 2.0)) : 78;
      const accMax = allAccY.length ? Math.min(100, Math.ceil(Math.max(...allAccY) + 1.5)) : 95;
      renderChart("rpChartAcc", "rpTipAcc", accSeries, {
        minY: accMin,
        maxY: Math.max(accMin + 2, accMax),
        fmtY: (v) => `${v.toFixed(1)}%`,
        fmtTip: (p, s) => `${s.label} : ${p.y.toFixed(2)} %`,
      });

      // Confiance moyenne (%) = exp(-val_loss) * 100
      const confPlot = valPts
        .filter((p) => p.val_loss != null)
        .map((p) => ({ x: p.iter, y: Math.exp(-p.val_loss) * 100, ppl: Math.exp(p.val_loss), loss: p.val_loss }));
      const cMin = confPlot.length ? Math.max(40, Math.floor(Math.min(...confPlot.map((p) => p.y)) - 2)) : 60;
      const cMax = confPlot.length ? Math.min(100, Math.ceil(Math.max(...confPlot.map((p) => p.y)) + 2)) : 80;
      renderChart("rpChartConf", "rpTipConf", [
        { label: "Confiance", color: cRound, pts: confPlot, dots: true, fill: true, width: 2.3 },
      ], {
        minY: cMin,
        maxY: Math.max(cMin + 4, cMax),
        fmtY: (v) => `${v.toFixed(0)}%`,
        fmtTip: (p) => `Confiance : ${p.y.toFixed(1)} % (PPL ${p.ppl.toFixed(2)})`,
      });

      // Santé : Écart Val - Train (overfitting) & Gain par éval (-Δ val_loss)
      const gapPlot = valPts
        .map((p) => {
          const tNear = nearestTrainEma(p.iter);
          return tNear != null ? { x: p.iter, y: p.val_loss - tNear } : null;
        })
        .filter(Boolean);
      const gainPlot = [];
      for (let i = 1; i < valPts.length; i++) {
        gainPlot.push({
          x: valPts[i].iter,
          y: valPts[i - 1].val_loss - valPts[i].val_loss,
        });
      }
      const healthVals = [...gapPlot.map((p) => p.y), ...gainPlot.map((p) => p.y), 0, 0.065];
      const hMin = Math.min(-0.015, Math.min(...healthVals) - 0.01);
      const hMax = Math.max(0.07, Math.max(...healthVals) + 0.01);
      renderChart("rpChartHealth", "rpTipHealth", [
        { label: "Écart Val−Train", color: cBad, pts: gapPlot, dots: true, width: 2.2 },
        { label: "Gain (−Δ val)", color: cOk, pts: gainPlot, dots: true, width: 2.2 },
      ], {
        minY: hMin,
        maxY: hMax,
        refLines: [
          { y: 0, color: cMuted, dash: "3,3", width: 1.0 },
          { y: 0.06, color: cBad, dash: "5,4", width: 1.2 },
        ],
        fmtY: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`,
        fmtTip: (p, s) => `${s.label} : ${p.y >= 0 ? "+" : ""}${p.y.toFixed(4)}`,
      });

      const tpsVals = trPts.map((p) => p.tps);
      const tpsEma = ema(tpsVals, 0.25);
      const tpsRaw = trPts.map((p) => ({ x: p.iter, y: p.tps }));
      const tpsPlot = RP.useEma ? trPts.map((p, i) => ({ x: p.iter, y: tpsEma[i] })) : tpsRaw;
      renderChart("rpChartTps", "rpTipTps", [
        { label: "BF16", color: cBlue, pts: tpsPlot, rawPts: RP.useEma ? tpsRaw : null, fill: true },
      ], {
        minY: 0,
        maxY: Math.max(4500, ...tpsVals.filter(Boolean).map((v) => v * 1.12)),
        refLine: { y: 154, color: cMuted },
        fmtY: (v) => `${Math.round(v)}`,
        fmtTip: (p) => `${Math.round(p.y)} tok/s (${(p.y / 154).toFixed(1)}× Mac)`,
      });

      const memPlot = trPts.map((p) => ({ x: p.iter, y: p.peak_gb }));
      renderChart("rpChartMem", "rpTipMem", [
        { label: "VRAM Pic", color: cSlope, pts: memPlot, fill: true },
      ], {
        minY: 0,
        maxY: Math.ceil(g.vram_total_gb || 80),
        refLine: { y: 74, color: cBad },
        fmtY: (v) => `${v.toFixed(0)} Go`,
        fmtTip: (p) => `VRAM Pic : ${p.y.toFixed(1)} / ${(g.vram_total_gb || 80).toFixed(0)} Go`,
      });

      const lrPlot = trPts.map((p) => ({ x: p.iter, y: p.lr }));
      renderChart("rpChartLr", "rpTipLr", [
        { label: "LR", color: cWarn, pts: lrPlot, fill: true },
      ], {
        minY: 0,
        maxY: Math.max(1.1e-4, ...lrPlot.map((p) => (p.y || 0) * 1.1)),
        fmtY: (v) => v.toExponential(0),
        fmtTip: (p) => `LR : ${p.y.toExponential(2)}`,
      });

      RP.rawLog = d.log_tail || "";
      applyLogFilter();
      const liveVal3d = [...valPts].reverse().find((p) => p.val_acc_3d != null) || null;
      await refreshAudits(liveVal3d, d.run_name);
    } catch (err) {
      const off = document.getElementById("rpOffline");
      if (off) { off.hidden = false; off.textContent = "Erreur RunPod : " + err.message; }
    } finally {
      RP.inFlight = false;
      clearTimeout(RP.timer);
      if (S.tab === "runpod") RP.timer = setTimeout(refreshRunpod, 5000);
    }
  }

  async function refreshAudits(liveVal3d = null, runName = "") {
    try {
      const res = await api("/api/runpod/audits");
      const list = res.audits || [];
      const wrap = document.getElementById("rpAuditWrap");
      const galCard = document.getElementById("rpGalCard");
      if (!list.length && !liveVal3d) {
        if (wrap) wrap.hidden = true;
        if (galCard) galCard.hidden = true;
        return;
      }
      const latest = list.length ? list[list.length - 1] : null;
      if (wrap) wrap.hidden = false;

      const t3 = liveVal3d || (latest && latest.token_3d) || {};
      const g3 = (latest && latest.gen_3d) || {};
      if (liveVal3d) {
        document.getElementById("rp3dTitle").textContent = `Précision des vrais choix 3D · Live ${runName} step ${liveVal3d.iter}`;
      } else if (latest) {
        document.getElementById("rp3dTitle").textContent = `Précision des vrais choix 3D · step ${latest.step}`;
      }
      document.getElementById("rp3dBadge").textContent = t3.val_acc_3d != null
        ? `Choix 3D : ${(t3.val_acc_3d * 100).toFixed(1)} %`
        : "—";

      const axes = [
        { lbl: "Choix 3D combinés", val: t3.val_acc_3d, share: t3.val_share_3d, col: "var(--accent)", bold: true },
        { lbl: "Type de pièce LEGO", val: t3.val_acc_part, share: t3.val_share_part, col: "var(--k-curved)" },
        { lbl: "Couleur LDraw", val: t3.val_acc_color, share: t3.val_share_color, col: "var(--warn)" },
        { lbl: "Branchement 3D (parent · stud · yaw)", val: t3.val_acc_conn, share: t3.val_share_conn, col: "var(--k-slope)" },
        { lbl: "Syntaxe mécanique (|, stud, IDs)", val: t3.val_acc_syntax, share: t3.val_share_syntax, col: "var(--muted)" },
      ];
      document.getElementById("rp3dBars").innerHTML = axes.map((a) => {
        const pct = (a.val || 0) * 100;
        const sh = a.share != null ? ` (${(a.share * 100).toFixed(0)} % des tokens)` : "";
        return `
          <div class="rp-bar-row ${a.bold ? "is-main" : ""}">
            <div class="rp-bar-lbl"><span>${a.lbl}<small>${sh}</small></span><b>${pct.toFixed(1)} %</b></div>
            <div class="rp-bar-bg"><div style="width:${pct.toFixed(1)}%;background:${a.col}"></div></div>
          </div>`;
      }).join("");

      const colRate = ((g3.collision_attempt_rate || 0) * 100).toFixed(1);
      const synRate = ((g3.syntax_error_rate || 0) * 100).toFixed(1);
      document.getElementById("rpGenBadge").textContent =
        `Collisions ${colRate} % · Syntaxe ${synRate} % · Moy ${g3.avg_parts || 0}p`;
      const rows = (g3.items || []).map((it) => `
        <tr>
          <td>${it.label}</td>
          <td>${it.n_parts} p.</td>
          <td>${it.rejected_collision}</td>
          <td>${it.rejected_syntax}</td>
          <td>${it.rejected_repeat || 0}</td>
          <td>${it.phys_score != null ? it.phys_score.toFixed(2) : "—"}</td>
        </tr>`).join("");
      document.getElementById("rpGenTable").innerHTML = `
        <table class="trf-table rp-3d-tbl">
          <thead><tr><th>Modèle témoin</th><th>Pièces</th><th>Coll. 3D</th><th>Err. syn</th><th>Boucles</th><th>Score phy</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;

      if (latest && latest.gallery_url && galCard) {
        galCard.hidden = false;
        document.getElementById("rpGalTitle").textContent =
          `Galerie visuelle BF16 · step ${latest.step} (${latest.timestamp ? latest.timestamp.slice(11, 16) : ""})`;
        const img = document.getElementById("rpGalImg");
        img.src = latest.gallery_url + "?t=" + encodeURIComponent(latest.timestamp || "");
        img.onclick = () => {
          const lb = document.getElementById("lightbox");
          if (lb) {
            lb.innerHTML = `<img src="${img.src}" alt="Galerie BF16">`;
            lb.hidden = false;
          }
        };
      }
    } catch (e) {
      // silencieux si pas encore d'audit
    }
  }

  window.pageRunpod = async function pageRunpod() {
    S.tab = "runpod";
    mountLayout();
    const sel = h("select", { id: "rpRunSelect" });
    sel.addEventListener("change", (e) => { RP.selected = e.target.value; RP.userPicked = true; refreshRunpod(); });
    const emaBtn = h("button", { class: "btn small" + (RP.useEma ? " on" : ""), id: "rpEmaBtn" }, RP.useEma ? "Lissage EMA : actif" : "Lissage EMA : brut");
    emaBtn.addEventListener("click", () => {
      RP.useEma = !RP.useEma;
      emaBtn.textContent = RP.useEma ? "Lissage EMA : actif" : "Lissage EMA : brut";
      emaBtn.classList.toggle("on", RP.useEma);
      refreshRunpod();
    });
    const refBtn = h("button", { class: "btn small" }, "Rafraîchir");
    refBtn.addEventListener("click", () => refreshRunpod());

    $("#pageHead").replaceChildren(
      h("div", { class: "ph-meta" }, h("span", {}, "Entraînement cloud · Qwen3.5-9B VLM")),
      h("h1", {}, "Entraînement RunPod"),
      h("p", { class: "lede", id: "rpHeadSub" }, "Connexion au pod RunPod…"),
      h("div", { class: "rp-toolbar" },
        h("label", { class: "runpick" }, "Run ", sel),
        emaBtn,
        refBtn));

    showPanels(["page-runpod"]);
    await refreshRunpod();
  };

  window.addEventListener("bf-theme-change", () => {
    if (S.tab === "runpod") refreshRunpod();
  });
})();
