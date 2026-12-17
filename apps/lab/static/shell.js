// Brick Forge Lab — coquille : routeur, navigation, cahier de recherche, indicateur en direct.
//
// Routes :
//   #/                         cahier de recherche (accueil)
//   #/note/<id>                une entrée du cahier (research/notes/<id>.md), avec son suivi en direct
//   #/sujet/<nom>/<onglet>     un sujet : modele | comparer | vues | annoter | mesures | historique
//   #/bac-a-sable              construire soi-même
//   #/explorateur[/<num>]      vrais sets LEGO (Rebrickable + 3D OMR LDraw) : catalogue, inventaire, vue 3D, notice
//   #/calibrage[/resultats]    calibrage du juge : comparer des modèles deux par deux (application calibrage/, servie sous /calibrage/)
//
// Ajouter une recherche : écrire research/notes/NN-titre.md (en-tête title/date/status/summary/cover/
// metrics/live/subject). Elle apparaît dans la navigation et sur l'accueil, sans toucher au code.
"use strict";

const SUBJECT_TABS = [
  { id: "modele", tab: "assembler", label: "Modèle 3D" },
  { id: "comparer", tab: "comparer", label: "Comparer aux photos" },
  { id: "vues", tab: "vues", label: "Vues Gemini" },
];
const ARCHIVE_TABS = [
  { id: "annoter", tab: "annoter", label: "Annoter" },
  { id: "mesures", tab: "mesures", label: "Mesures" },
  { id: "historique", tab: "historique", label: "Historique" },
];
const LIVE_PANELS = { training: "entrainement", compare: "comparer" };
const STATUS_CLASS = { "en cours": "run", "terminé": "ok", "écarté": "off", "archivé": "off", "abandonné": "off" };

const SH = { notes: [], route: null };

function showPanels(ids) {
  $$(".panel").forEach((p) => (p.hidden = !ids.includes(p.id)));
}
const statusChip = (st) => h("span", { class: "status " + (STATUS_CLASS[st] || "") }, st || "—");

// ------------------------------------------------------------------ navigation

window.renderNav = function renderNav() {
  const r = SH.route || {};
  $$('[data-nav="home"]').forEach((a) => a.setAttribute("aria-current", String(r.kind === "home")));
  $$('[data-nav="sandbox"]').forEach((a) => a.setAttribute("aria-current", String(r.kind === "sandbox")));
  $$('[data-nav="explorer"]').forEach((a) => a.setAttribute("aria-current", String(r.kind === "explorer")));
  $$('[data-nav="calibrage"]').forEach((a) => a.setAttribute("aria-current", String(r.kind === "calibrage")));
  $$('[data-nav="runpod"]').forEach((a) => a.setAttribute("aria-current", String(r.kind === "runpod")));
  $("#navNotes").replaceChildren(...SH.notes.slice().reverse().map((n) =>
    h("a", { class: "navnote", href: `#/note/${n.id}`, "aria-current": String(r.kind === "note" && r.id === n.id) },
      h("i", { class: "dot " + (STATUS_CLASS[n.status] || "") }), h("span", {}, n.title))));
  $("#navSubjects").replaceChildren(...(S.subjects || []).map((s) =>
    h("a", { class: "navsubj", href: `#/sujet/${s.name}/modele`, "aria-current": String(r.kind === "subject" && r.subject === s.name) },
      s.thumb ? h("img", { src: s.thumb, alt: "", loading: "lazy" }) : h("span", { class: "noimg" }),
      h("span", {}, h("b", {}, s.name.replace(/^lego_/, "").replace(/_/g, " ")), h("small", {}, `${s.views.length} vues`)))));
};

function parseRoute() {
  const safeDec = (s) => { try { return decodeURIComponent(s); } catch { return s; } };
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(safeDec);
  if (parts[0] === "note" && parts[1]) return { kind: "note", id: parts[1] };
  if (parts[0] === "sujet" && parts[1]) return { kind: "subject", subject: parts[1], tab: parts[2] || "modele" };
  if (parts[0] === "bac-a-sable") return { kind: "sandbox" };
  if (parts[0] === "explorateur") return { kind: "explorer", num: parts[1], file: parts[2] };
  if (parts[0] === "calibrage") return { kind: "calibrage", vue: parts[1] === "resultats" ? "resultats" : "juger" };
  if (parts[0] === "runpod") return { kind: "runpod" };
  return { kind: "home" };
}

async function route() {
  const r = parseRoute();
  SH.route = r;
  renderNav();
  $("#pageHead").classList.toggle("is-note", r.kind === "note");
  $("#segBar").hidden = true;
  window.scrollTo(0, 0);
  try {
    if (r.kind === "home") await pageHome();
    else if (r.kind === "note") await pageNote(r.id);
    else if (r.kind === "sandbox") await pageSandbox();
    else if (r.kind === "explorer") await pageExplorer(r.num, r.file);
    else if (r.kind === "calibrage") pageCalibrage(r.vue);
    else if (r.kind === "runpod") await pageRunpod();
    else await pageSubject(r.subject, r.tab);
  } catch (e) {
    $("#pageHead").replaceChildren(h("h1", {}, "Erreur"));
    showPanels(["page-home"]);
    $("#page-home").replaceChildren(h("div", { class: "notice" }, e.message));
  }
}

// ------------------------------------------------------------------ calibrage du juge

function pageCalibrage(vue) {
  S.tab = "calibrage";
  const src = vue === "resultats" ? "/calibrage/stats" : "/calibrage/";
  $("#pageHead").replaceChildren(
    h("h1", {}, "Calibrage du juge"),
    h("p", { class: "muted" }, "Compare des modèles deux par deux. Tes choix servent à vérifier le juge IA (note 25). Clavier : ← → ↓."),
    h("div", { class: "calib-tabs" },
      h("a", { class: "btn" + (vue === "juger" ? " on" : ""), href: "#/calibrage" }, "Juger des paires"),
      h("a", { class: "btn" + (vue === "resultats" ? " on" : ""), href: "#/calibrage/resultats" }, "Résultats"),
      h("a", { class: "btn ghost", href: src, target: "_blank", rel: "noopener" }, "Ouvrir dans un onglet ↗")));
  showPanels(["page-calibrage"]);
  const el = $("#page-calibrage");
  const cur = el.querySelector("iframe");
  if (cur && cur.dataset.src === src) return;
  const f = h("iframe", { class: "calib-frame", src, title: "Calibrage du juge", "data-src": src });
  f.addEventListener("load", () => { if (S.tab === "calibrage") f.focus(); });
  el.replaceChildren(f);
}

// ------------------------------------------------------------------ accueil

async function pageHome() {
  S.tab = "home";
  $("#pageHead").replaceChildren();
  showPanels(["page-home"]);
  const el = $("#page-home");
  const ov = await api("/api/overview");
  const latest = SH.notes[0];
  const steps = [
    ["Photo", "le sujet à reproduire"], ["Concept Gemini", "modèle en briques imaginé"], ["6 vues", "face, profil, dessus…"],
    ["Pièces", "reconnues dans les images"], ["Assemblage", "emboîté et vérifié"], ["Notice", "étape par étape"]];
  const done = { 0: "ok", 1: "ok", 2: "ok", 3: "run", 4: "run", 5: "" };
  el.replaceChildren(
    h("section", { class: "hero" },
      h("p", { class: "eyebrow" }, "Cahier de recherche · Brick Forge"),
      h("h1", {}, "De la photo au modèle en briques constructible"),
      h("p", { class: "lede" }, "Une image de chat, de voiture ou de tortue devient un vrai modèle : pièces réelles, assemblage vérifié, notice de montage. Ce cahier suit chaque piste explorée, ses résultats et ce qui tourne en ce moment."),
      h("div", { class: "pipeline" }, steps.map(([t, d], i) =>
        h("div", { class: "step " + (done[i] || "") }, h("b", {}, t), h("small", {}, d))))),
    h("dl", { class: "kpis hero-kpis" },
      kpiTile("Recherches menées", ov.notes),
      kpiTile("Sujets", ov.subjects),
      kpiTile("Pièces posées dans les modèles", ov.parts_placed.toLocaleString("fr-FR")),
      kpiTile("Meilleure ressemblance", ov.best_silhouette ? Math.round(ov.best_silhouette.value * 100) + " %" : "—",
        ov.best_silhouette ? "silhouette, " + ov.best_silhouette.subject.replace(/^lego_/, "") : "")),
    latest ? h("a", { class: "now", href: `#/note/${latest.id}` },
      h("span", { class: "eyebrow" }, "En ce moment"), h("b", {}, latest.title), h("span", {}, latest.summary),
      h("span", { class: "live-inline", id: "nowLive" })) : null,
    h("h2", { class: "sec" }, "Toutes les recherches"),
    h("div", { class: "timeline" }, SH.notes.map(noteCard)));
  updateLive();
}

function kpiTile(label, value, sub) {
  let main = String(value), extra = sub || "";
  if (!extra) {
    const m = main.match(/^([^(]+?)\s*\(([^)]+)\)\s*$/);
    if (m && m[1].trim().length >= 1) { main = m[1].trim(); extra = m[2].trim(); }
  }
  const ddCls = main.length > 16 ? "is-long" : "";
  return h("div", { class: "kpi" }, h("dt", {}, label), h("dd", { class: ddCls }, main), extra ? h("small", {}, extra) : null);
}

function noteCard(n) {
  return h("a", { class: "notecard", href: `#/note/${n.id}` },
    n.cover ? h("img", { src: n.cover, alt: "", loading: "lazy" }) : h("div", { class: "nocover" }),
    h("div", { class: "nc-body" },
      h("div", { class: "nc-meta" }, statusChip(n.status), h("span", {}, n.date)),
      h("h3", {}, n.title),
      h("p", {}, n.summary),
      n.metrics.length ? h("ul", { class: "nc-metrics" }, n.metrics.slice(0, 3).map((m) => h("li", {}, h("small", {}, m.label), h("b", {}, m.value)))) : null));
}

// ------------------------------------------------------------------ entrée du cahier

async function pageNote(id) {
  const n = await api(`/api/journal/${id}`);
  const ph = $("#pageHead");
  ph.classList.add("is-note");
  ph.replaceChildren(
    h("div", { class: "ph-meta" }, h("a", { href: "#/" }, "Cahier"), h("span", {}, "/"), statusChip(n.status), h("span", {}, n.date)),
    h("h1", {}, n.title),
    h("p", { class: "lede" }, n.summary),
    n.authors && n.authors.length ? h("p", { class: "authors" }, "Auteurs : " + n.authors.join(", ")) : null,
    n.tags && n.tags.length ? h("div", { class: "ph-tags" }, n.tags.map((t) => h("span", { class: "tag" }, t))) : null);
  const body = h("article", { class: "note" });
  body.innerHTML = n.html;

  // Enveloppe les tableaux pour scroll horizontal propre et style carte
  body.querySelectorAll("table").forEach((tbl) => {
    const wrap = h("div", { class: "note-table-wrap" });
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.appendChild(tbl);
  });

  // Transforme les images seules en figures pleine largeur avec légende + zoom
  if (n.live !== "galerie-bh") {
    body.querySelectorAll("p").forEach((p) => {
      if (p.children.length === 1 && p.children[0].tagName === "IMG" && p.textContent.trim() === "") {
        const img = p.children[0];
        const fig = h("figure", { class: "note-fig" });
        fig.appendChild(img);
        fig.appendChild(h("figcaption", {}, h("span", {}, img.alt || ""), h("span", { class: "fig-zoom" }, "Agrandir ⤢")));
        p.replaceWith(fig);
      }
    });
  }

  // Sommaire automatique pour les notes longues (>= 3 sections h2)
  const h2s = Array.from(body.querySelectorAll("h2"));
  let toc = null;
  if (h2s.length >= 3) {
    toc = h("nav", { class: "note-toc", "aria-label": "Sommaire" },
      h("span", { class: "note-toc-lbl" }, "Sommaire"),
      ...h2s.map((el, i) => {
        const sid = `sec-${i}-${el.textContent.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 32)}`;
        el.id = sid;
        const a = h("a", { href: `#${sid}` }, el.textContent);
        a.addEventListener("click", (ev) => { ev.preventDefault(); el.scrollIntoView({ behavior: "smooth", block: "start" }); });
        return a;
      }));
  }

  const g3d = ["galerie-bh", "i3d", "fill-live", "train-fill"].includes(n.live) ? h("div", { class: n.live === "fill-live" || n.live === "train-fill" ? "flv-host" : "bhg-host" }) : null;
  $("#page-note").replaceChildren(
    n.metrics.length ? h("dl", { class: "kpis" }, n.metrics.map((m) => kpiTile(m.label, m.value))) : null,
    toc || "",
    g3d || "",
    body,
    n.live && !g3d ? h("h2", { class: "sec live-title" }, h("i", { class: "dot run" }), "Suivi en direct") : "");
  if (g3d) (n.live === "i3d" ? I3D.mount(g3d) : n.live === "fill-live" ? FLV.mount(g3d) : n.live === "train-fill" ? TRF.mount(g3d) : BHG.mount(g3d, body));
  if (n.live !== "galerie-bh") body.querySelectorAll("img").forEach((img) => img.addEventListener("click", () => openLightbox(img.src.replace(/\/thumb\/(.*?)\?w=\d+/, "/$1"))));
  const panels = ["page-note"];
  if (n.live === "training") {
    S.tab = "entrainement";
    panels.push("tab-entrainement");
    showPanels(panels);
    renderTraining();
  } else if (n.live === "compare" && n.subject) {
    if (S.subject !== n.subject || !S.detail) await selectSubject(n.subject);
    S.tab = "comparer";
    panels.push("tab-comparer");
    showPanels(panels);
    renderComparer();
  } else {
    S.tab = "note";
    showPanels(panels);
  }
}

// ------------------------------------------------------------------ sujet

async function pageSubject(name, tabId) {
  const all = SUBJECT_TABS.concat(ARCHIVE_TABS);
  const t = all.find((x) => x.id === tabId) || SUBJECT_TABS[0];
  if (S.subject !== name || !S.detail) await selectSubject(name, S.pendingRun);
  else if (S.pendingRun) await selectSubject(name, S.pendingRun);
  S.pendingRun = null;
  const subj = (S.subjects || []).find((s) => s.name === name);
  const link = (x) => h("a", { class: "subtab", href: `#/sujet/${name}/${x.id}`, "aria-current": String(x.id === t.id) }, x.label);
  $("#pageHead").replaceChildren(
    h("div", { class: "ph-subject" },
      subj && subj.thumb ? h("img", { src: subj.thumb, alt: "" }) : null,
      h("div", {}, h("div", { class: "ph-meta" }, h("span", {}, "Sujet")), h("h1", {}, name.replace(/^lego_/, "").replace(/_/g, " ")))),
    h("nav", { class: "subtabs" }, SUBJECT_TABS.map(link), h("span", { class: "subsep" }, "Archive SAM"), ARCHIVE_TABS.map(link)));
  $("#segBar").hidden = !SAM_TABS.includes(t.tab);
  S.tab = t.tab;
  showPanels(["tab-" + t.tab]);
  await renderAll();
}

// ------------------------------------------------------------------ indicateur en direct (Mac Studio)

let liveTimer = null, liveData = null, liveInFlight = false;
async function updateLive() {
  if (liveInFlight) return;
  liveInFlight = true;
  clearTimeout(liveTimer);
  try { liveData = await api("/api/train/status"); }
  catch (e) { liveData = null; }
  finally { liveInFlight = false; }
  const b = $("#liveBadge");
  if (liveData) {
    const ep = Math.max((liveData.epochs || []).length, liveData.current_epoch || 0);
    const txt = liveData.phase === "génération" ? `génération ${Math.round(100 * liveData.images / liveData.images_total)} %`
      : liveData.phase === "entraînement" ? `entraînement ${ep}/${liveData.epochs_total}` : liveData.phase;
    const active = ["génération", "entraînement"].includes(liveData.phase);
    b.replaceChildren(h("i", { class: "dot " + (active ? "run pulse" : "ok") }), h("span", {}, h("small", {}, "Mac Studio · détecteur"), h("b", {}, txt)));
    b.hidden = false;
    const now = $("#nowLive");
    if (now) now.replaceChildren(h("i", { class: "dot " + (active ? "run pulse" : "ok") }), " ", txt);
  } else {
    b.hidden = true;
  }
  clearTimeout(liveTimer);
  liveTimer = setTimeout(updateLive, 15000);
}

// ------------------------------------------------------------------ thème clair / sombre

function initThemeToggle() {
  const btn = $("#themeToggle");
  if (!btn) return;
  const isDark = () => {
    const t = document.documentElement.dataset.theme;
    if (t === "dark") return true;
    if (t === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  };
  const syncBtn = () => {
    const d = isDark();
    btn.textContent = d ? "☀️" : "🌙";
    btn.title = d ? "Passer en mode clair" : "Passer en mode sombre";
  };
  syncBtn();
  btn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("bf-theme", next); } catch (e) {}
    syncBtn();
    window.dispatchEvent(new CustomEvent("bf-theme-change", { detail: { theme: next } }));
  });
}

// ------------------------------------------------------------------ démarrage

async function boot() {
  initThemeToggle();
  // le cahier et les sujets en parallèle ; le catalogue et la 3D ne bloquent pas l'affichage
  const [notes] = await Promise.all([api("/api/journal"), loadSubjects(), initApp()]);
  SH.notes = notes;
  window.addEventListener("hashchange", route);
  await route();
  setTimeout(updateLive, 800);
}
boot().catch((e) => document.body.prepend(h("div", { class: "notice" }, "Erreur au démarrage : " + e.message)));
