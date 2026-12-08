"""Observabilité complète et génération du rapport visuel HTML étape par étape.

Rôle :
- Enregistrer tout ce que chaque étape produit dans `data/atelier/<run>/trace/` :
  plan de l'Architecte, brief exact de chaque sous-agent, rendus isolés et en contexte,
  statistiques de rejets stricts, rapport d'agrégation, jugements à l'aveugle avant/après,
  actions de finitions et décision anti-régression.
- Générer un `rapport.html` autonome et lisible directement dans un navigateur.
"""

from __future__ import annotations

import html
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


class RunTrace:
    """Journal structuré d'un lancement complet de l'orchestrateur."""

    def __init__(self, trace_dir: Path, run_name: str, subject: str, provider: str, model: str):
        self.dir = trace_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.img_dir = self.dir / "images"
        self.img_dir.mkdir(exist_ok=True)
        self.events_path = self.dir / "events.jsonl"
        self._lock = threading.Lock()
        self.t0 = time.time()
        self.meta: dict[str, Any] = {
            "run_name": run_name,
            "subject": subject,
            "provider": provider,
            "model": model,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "tokens_in": 0,
            "tokens_out": 0,
            "llm_calls": 0,
        }
        self.plan: dict[str, Any] | None = None
        self.plan_warnings: list[str] = []
        self.waves_meta: list[list[str]] = []
        self.ref_image: str | None = None
        self.members: list[dict[str, Any]] = []
        self.merges: list[dict[str, Any]] = []
        self.aggregate_render: str | None = None
        self.aggregate_check: dict[str, Any] | None = None
        self.judge_before: dict[str, Any] | None = None
        self.finisher: dict[str, Any] | None = None
        self.judge_after: dict[str, Any] | None = None
        self.final_render: str | None = None
        self.final_check: dict[str, Any] | None = None
        self.anti_regression: dict[str, Any] | None = None

    def copy_image(self, src_path: str | None, label: str) -> str | None:
        """Copie un rendu/image dans `trace/images/` et retourne le chemin relatif pour `rapport.html`."""
        if not src_path:
            return None
        src = Path(src_path)
        if not src.exists():
            return None
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
        ext = src.suffix or ".png"
        dst = self.img_dir / f"{safe}{ext}"
        with self._lock:
            shutil.copy2(src, dst)
        return f"images/{dst.name}"

    def log_event(self, phase: str, kind: str, data: dict[str, Any]) -> None:
        entry = {
            "t": round(time.time() - self.t0, 2),
            "phase": phase,
            "kind": kind,
            **data,
        }
        with self._lock:
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def add_usage(self, tokens_in: int, tokens_out: int) -> None:
        with self._lock:
            self.meta["tokens_in"] += int(tokens_in)
            self.meta["tokens_out"] += int(tokens_out)
            self.meta["llm_calls"] += 1

    def save_json(self, filename: str, payload: Any) -> Path:
        p = self.dir / filename
        with self._lock:
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return p

    def write_html_report(self) -> Path:
        """Génère le rapport visuel complet `rapport.html` montrant chaque étape du pipeline."""
        self.meta["duration_s"] = round(time.time() - self.t0, 1)
        self.save_json("summary.json", {
            "meta": self.meta,
            "plan": self.plan,
            "waves": self.waves_meta,
            "members": self.members,
            "merges": self.merges,
            "aggregate_check": self.aggregate_check,
            "judge_before": self.judge_before,
            "finisher": self.finisher,
            "judge_after": self.judge_after,
            "final_check": self.final_check,
            "anti_regression": self.anti_regression,
        })

        parts_html: list[str] = []
        parts_html.append(self._render_header())
        parts_html.append(self._render_plan_section())
        parts_html.append(self._render_members_section())
        parts_html.append(self._render_aggregation_section())
        parts_html.append(self._render_judge_and_finisher_section())

        doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Brick Forge Orchestrateur — {_esc(self.meta['run_name'])}</title>
  <style>
    :root {{
      --bg: #0f1115; --card: #171a21; --card2: #1e232d; --border: #2a3140;
      --text: #e6e9ef; --muted: #9aa4b2; --accent: #f59e0b; --ok: #22c55e; --bad: #ef4444; --info: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; line-height: 1.5; }}
    .wrap {{ max-width: 1280px; margin: 0 auto; }}
    h1, h2, h3 {{ margin: 0 0 12px; }}
    h1 {{ font-size: 1.7rem; }}
    h2 {{ font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-top: 28px; color: var(--accent); }}
    .grid {{ display: grid; gap: 16px; }}
    .grid-2 {{ grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }}
    .grid-4 {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
    .kpi {{ background: var(--card2); border-radius: 10px; padding: 12px 14px; }}
    .kpi .lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
    .badge.ok {{ background: rgba(34,197,94,.18); color: var(--ok); }}
    .badge.bad {{ background: rgba(239,68,68,.18); color: var(--bad); }}
    .badge.info {{ background: rgba(56,189,248,.18); color: var(--info); }}
    .badge.warn {{ background: rgba(245,158,11,.18); color: var(--accent); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    img {{ max-width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; display: block; }}
    pre {{ background: #0b0d11; border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow-x: auto; font-size: 0.8rem; color: #cbd5e1; white-space: pre-wrap; }}
    details {{ margin-top: 10px; }}
    summary {{ cursor: pointer; color: var(--info); font-weight: 600; font-size: 0.88rem; }}
    .muted {{ color: var(--muted); font-size: 0.88rem; }}
    .img-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; }}
    figure {{ margin: 0; }}
    figcaption {{ font-size: 0.8rem; color: var(--muted); margin-top: 4px; }}
  </style>
</head>
<body>
  <div class="wrap">
    {''.join(parts_html)}
  </div>
</body>
</html>
"""
        out = self.dir / "rapport.html"
        out.write_text(doc, encoding="utf-8")
        return out

    # ------------------------------------------------------------------ sections HTML

    def _render_header(self) -> str:
        chk = self.final_check or self.aggregate_check or {}
        ok = not chk.get("volent") and not chk.get("collisions")
        badge = '<span class="badge ok">buildcheck VERT</span>' if ok else '<span class="badge bad">buildcheck ROUGE</span>'
        pieces = chk.get("pièces", "—")
        ref_img_html = (
            f'<figure style="max-width:220px;"><img src="{_esc(self.ref_image)}" alt="Référence"><figcaption>Image de référence</figcaption></figure>'
            if self.ref_image
            else ""
        )
        return f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;">
            <div>
              <h1>Orchestrateur Brick Forge — {_esc(self.meta['subject'])}</h1>
              <div class="muted">Run <code>{_esc(self.meta['run_name'])}</code> · {_esc(self.meta['provider'])} / <code>{_esc(self.meta['model'])}</code> · {_esc(self.meta['started_at'])} · {badge}</div>
            </div>
            {ref_img_html}
          </div>
          <div class="grid grid-4" style="margin-top:14px;">
            <div class="kpi"><div class="lbl">Pièces finales</div><div class="val">{_esc(pieces)}</div></div>
            <div class="kpi"><div class="lbl">Durée totale</div><div class="val">{_esc(self.meta.get('duration_s', 0))} s</div></div>
            <div class="kpi"><div class="lbl">Appels LLM</div><div class="val">{_esc(self.meta['llm_calls'])}</div></div>
            <div class="kpi"><div class="lbl">Tokens (in / out)</div><div class="val">{_esc(self.meta['tokens_in'])} / {_esc(self.meta['tokens_out'])}</div></div>
          </div>
        </div>
        """

    def _render_plan_section(self) -> str:
        if not self.plan:
            return ""
        c = self.plan.get("conception", {})
        waves_str = " → ".join(f"Vague {i+1} [{', '.join(w)}]" for i, w in enumerate(self.waves_meta))
        rows = []
        for m in self.plan.get("membres", []):
            rows.append(
                f"<tr>"
                f"<td><b>{_esc(m['nom'])}</b><br><code>{_esc(m['id'])}</code></td>"
                f"<td>{_esc(', '.join(m.get('depends_on') or ['socle']))}</td>"
                f"<td><code>{_esc(json.dumps(m.get('boite')))}</code></td>"
                f"<td>{_esc(m.get('description_detaillee'))}<br><span class='muted'>Traits : {_esc(', '.join(m.get('traits_cles') or []))}</span></td>"
                f"<td><b>Entrée :</b> {_esc(m.get('liaison_entree'))}<br><b>Sortie :</b> {_esc(m.get('liaison_sortie') or '—')}</td>"
                f"</tr>"
            )
        warns = ""
        if self.plan_warnings:
            warns = "<div class='muted' style='margin-top:8px;'><b>Avertissements DAG :</b><ul>" + "".join(
                f"<li>{_esc(w)}</li>" for w in self.plan_warnings
            ) + "</ul></div>"

        return f"""
        <h2>Phase 0 — Conception globale (Architecte)</h2>
        <div class="card">
          <div class="grid grid-2">
            <div>
              <p><b>Format :</b> {_esc(c.get('format_gabarit'))}</p>
              <p><b>Traits signature :</b> {_esc(' · '.join(c.get('traits_signature') or []))}</p>
              <p><b>Test silhouette :</b> {_esc(c.get('test_silhouette'))}</p>
              <p><b>Palette 3 couleurs :</b> {_esc(', '.join(c.get('palette_3_couleurs') or []))}</p>
            </div>
            <div>
              <p><b>Proportions cibles :</b> {_esc(c.get('proportions_cibles'))}</p>
              <p><b>Surprise LEGO :</b> {_esc(c.get('surprise_lego'))}</p>
              <p><b>Laissé de côté :</b> {_esc(', '.join(c.get('ce_qu_on_laisse_tomber') or []))}</p>
              <p><b>Vagues (DAG) :</b> <span class="badge info">{_esc(waves_str)}</span></p>
            </div>
          </div>
          {warns}
          <table style="margin-top:12px;">
            <thead><tr><th>Membre</th><th>Dépend de</th><th>Boîte réservée</th><th>Description détaillée</th><th>Contrats de liaison</th></tr></thead>
            <tbody>{''.join(rows)}</tbody>
          </table>
        </div>
        """

    def _render_members_section(self) -> str:
        if not self.members:
            return ""
        cards = []
        for m in self.members:
            st = m.get("stats", {})
            rej = st.get("mutations_rejected", 0)
            rej_causes = st.get("reject_causes") or {}
            rej_txt = f"{rej} ({', '.join(f'{k}:{v}' for k, v in rej_causes.items())})" if rej else "0"
            seq_badge = ' <span class="badge warn">rejoué séquentiel</span>' if m.get("replayed_sequential") else ""
            imgs = []
            if m.get("render_isolated"):
                imgs.append(f'<figure><img src="{_esc(m["render_isolated"])}" alt="Isolé"><figcaption>Membre isolé</figcaption></figure>')
            if m.get("render_context"):
                imgs.append(f'<figure><img src="{_esc(m["render_context"])}" alt="Contexte"><figcaption>Membre en contexte</figcaption></figure>')
            img_block = f'<div class="img-pair">{"".join(imgs)}</div>' if imgs else ""
            cards.append(
                f"""
                <div class="card">
                  <h3>Vague {_esc(m.get('wave'))} — {_esc(m.get('nom'))} (<code>{_esc(m.get('id'))}</code>){seq_badge}</h3>
                  <div class="muted">
                    Pièces ajoutées : <b>{_esc(m.get('added_parts', 0))}</b> ·
                    Appels outils : {_esc(st.get('calls', 0))} ·
                    Poses OK : {_esc(st.get('mutations_ok', 0))} ·
                    Rejets stricts : <b>{_esc(rej_txt)}</b> ·
                    Tours LLM : {_esc(m.get('turns', 0))}
                  </div>
                  <p style="margin:8px 0 0;"><b>Résumé sous-agent :</b> {_esc((m.get('done_summary') or {}).get('resume', '—'))}</p>
                  <div class="muted">Points de sortie signalés : <code>{_esc((m.get('done_summary') or {}).get('points_sortie_libres', []))}</code></div>
                  {img_block}
                  <details>
                    <summary>Voir le brief exact reçu (sans historique)</summary>
                    <pre>{_esc(m.get('brief', ''))}</pre>
                  </details>
                </div>
                """
            )
        return f'<h2>Phases 1..K — Sous-agents par membre (sans historique)</h2><div class="grid grid-2">{"".join(cards)}</div>'

    def _render_aggregation_section(self) -> str:
        if not self.aggregate_render and not self.merges:
            return ""
        notes = []
        for mg in self.merges:
            status = '<span class="badge ok">OK</span>' if mg.get("ok") else '<span class="badge warn">Conflits résolus</span>'
            notes.append(f"<li><b>Vague {mg.get('wave')}</b> {status} : {_esc(' | '.join(mg.get('notes') or []))}</li>")
        chk = self.aggregate_check or {}
        img_html = (
            f'<figure style="max-width:680px;margin-top:12px;"><img src="{_esc(self.aggregate_render)}" alt="Agrégé"><figcaption>Modèle agrégé (v{_esc(chk.get("version", "?"))}, {_esc(chk.get("pièces", "?"))} pièces — {_esc(chk.get("résumé", ""))})</figcaption></figure>'
            if self.aggregate_render
            else ""
        )
        return f"""
        <h2>Phase Agrégation — Fusion vérifiée par buildcheck</h2>
        <div class="card">
          <ul>{''.join(notes)}</ul>
          {img_html}
        </div>
        """

    def _render_judge_and_finisher_section(self) -> str:
        if not self.judge_before and not self.finisher:
            return ""
        jb = self.judge_before or {}
        ja = self.judge_after or {}
        fin = self.finisher or {}
        anti = self.anti_regression or {}

        def _judge_box(title: str, j: dict[str, Any]) -> str:
            if not j:
                return ""
            bl = j.get("blind") or {}
            cr = j.get("critique") or {}
            hyps = ", ".join(f"{h.get('sujet')} ({h.get('confiance_pct')}%)" for h in (bl.get("hypotheses") or []))
            defs = "".join(
                f"<li><b>{_esc(d.get('zone'))}</b> : {_esc(d.get('probleme'))} → <i>{_esc(d.get('action_recommandee'))}</i></li>"
                for d in (cr.get("defauts_prioritaires") or [])
            )
            return f"""
            <div class="card">
              <h3>{_esc(title)}</h3>
              <p><b>Test à l'aveugle :</b> {_esc(hyps or '—')}</p>
              <p><b>Score global :</b> {_esc(cr.get('score_global_sur_100', '—'))}/100 ·
                 Beauté : {_esc(cr.get('note_beaute_sur_10', bl.get('note_beaute_sur_10', '—')))}/10 ·
                 Proportions : {_esc(cr.get('note_proportions_sur_10', bl.get('note_proportions_sur_10', '—')))}/10</p>
              <p class="muted"><b>Ce qui aide :</b> {_esc(', '.join(bl.get('ce_qui_aide') or []))}</p>
              <p class="muted"><b>Ce qui gêne :</b> {_esc(', '.join(bl.get('ce_qui_gene') or []))}</p>
              {f'<ul>{defs}</ul>' if defs else ''}
            </div>
            """

        compare_imgs = ""
        if self.aggregate_render or self.final_render:
            compare_imgs = '<div class="img-pair">'
            if self.aggregate_render:
                compare_imgs += f'<figure><img src="{_esc(self.aggregate_render)}" alt="Avant finitions"><figcaption>Avant finitions (Agrégé)</figcaption></figure>'
            if self.final_render:
                compare_imgs += f'<figure><img src="{_esc(self.final_render)}" alt="Après finitions"><figcaption>Version retenue (Finale)</figcaption></figure>'
            compare_imgs += "</div>"

        fin_summary = ""
        if fin:
            st = fin.get("stats") or {}
            anti_txt = ""
            if anti:
                b_cls = "ok" if anti.get("kept") == "after" else "warn"
                anti_txt = f' <span class="badge {b_cls}">Anti-régression : {_esc(anti.get("decision", ""))}</span>'
            fin_summary = f"""
            <div class="card" style="margin-top:16px;">
              <h3>Agent de Finitions {anti_txt}</h3>
              <div class="muted">Tours LLM : {_esc(fin.get('turns', 0))} · Poses OK : {_esc(st.get('mutations_ok', 0))} · Rejets stricts : {_esc(st.get('mutations_rejected', 0))}</div>
              <p>{_esc((fin.get('done_summary') or {}).get('resume', '—'))}</p>
              {compare_imgs}
            </div>
            """

        return f"""
        <h2>Phase Juge amnésique &amp; Finitions</h2>
        <div class="grid grid-2">
          {_judge_box("Juge amnésique — AVANT finitions", jb)}
          {_judge_box("Juge amnésique — APRÈS finitions", ja)}
        </div>
        {fin_summary}
        """
