// Page de calibrage : une paire, un choix, la suivante. Le jeton reste dans le navigateur.
const $ = (s) => document.querySelector(s);
// ?jeton=… dans l'adresse : reprendre sa progression sur un autre appareil (lien donné dans les résultats perso)
const jetonUrl = new URLSearchParams(location.search).get('jeton');
if (jetonUrl) { localStorage.setItem('calibrage_jeton', jetonUrl); history.replaceState(null, '', location.pathname); }
let jeton = localStorage.getItem('calibrage_jeton');
let paire = null, debut = 0, occupe = false, tour = 0;
let google = false;  // version en ligne : connexion Google, le serveur reconnaît la personne par sa session

// Plusieurs personnes peuvent noter sur le même navigateur : chacune garde son propre jeton.
const profils = () => { try { const l = JSON.parse(localStorage.getItem('calibrage_profils') || '[]'); return Array.isArray(l) ? l : []; } catch { return []; } };
function memoriser(pseudo, j) {
  const l = profils().filter((p) => p.jeton !== j);
  l.unshift({ pseudo, jeton: j });
  localStorage.setItem('calibrage_profils', JSON.stringify(l.slice(0, 20)));
}
function montrer(id) {
  for (const s of ['connexion', 'inscription', 'jeu', 'fini']) $('#' + s).hidden = s !== id;
  $('#changer').hidden = id === 'inscription' || id === 'connexion';
  if (id === 'inscription') {
    const l = profils();
    $('#profils').hidden = !l.length;
    $('#liste-profils').replaceChildren(...l.map((p) => {
      const b = document.createElement('button');
      b.textContent = p.pseudo;
      b.onclick = async () => { jeton = p.jeton; localStorage.setItem('calibrage_jeton', jeton); try { afficher(await api('api/suivante?jeton=' + encodeURIComponent(jeton))); } catch (e) { erreur(e.message); } };
      return b;
    }));
    $('#moi').textContent = '';
  }
}
function erreur(m) { $('#erreur').textContent = m; $('#erreur').hidden = !m; }

async function api(url, corps) {
  const r = await fetch(url, corps ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corps) } : {});
  if (r.status === 401 && google) { montrer('connexion'); throw new Error('connexion'); }
  if (r.status === 401) {
    localStorage.setItem('calibrage_profils', JSON.stringify(profils().filter((p) => p.jeton !== jeton)));
    localStorage.removeItem('calibrage_jeton'); jeton = null; montrer('inscription'); throw new Error('réinscription');
  }
  if (!r.ok) {
    const err = new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

function afficher(rep) {
  erreur('');
  $('#compteur').textContent = rep.votes + ' choix faits';
  if (rep.pseudo) { $('#moi').textContent = rep.pseudo; if (!google) memoriser(rep.pseudo, jeton); }
  paire = rep.paire;
  if (!paire) { occupe = false; montrer('fini'); return; }
  montrer('jeu');
  $('#question').textContent = paire.texte;
  for (const c of document.querySelectorAll('.carte')) c.classList.remove('choisi');
  // on attend que les deux images soient chargées avant de lancer le chrono (même si l'URL ne change pas)
  occupe = true;
  const monTour = ++tour;
  let n = 0;
  const pret = () => { if (monTour === tour && ++n === 2) { debut = performance.now(); occupe = false; } };
  for (const [img, el] of [[$('#ia'), paire.a], [$('#ib'), paire.b]]) {
    const cible = new URL(el.url, location.href).href;
    if (img.src === cible && img.complete && img.naturalWidth > 0) {
      img.onload = img.onerror = null;
      pret();
    } else {
      img.onload = pret;
      img.onerror = pret;
      img.src = el.url;
    }
  }
  // précharger rien de plus : la suivante arrive avec la réponse au vote
}

async function choisir(choix) {
  if (!paire || occupe) return;
  occupe = true;
  if (choix !== 'egal') $(choix === 'a' ? '#ca' : '#cb').classList.add('choisi');
  try {
    afficher(await api('api/vote', { jeton, question: paire.question, choix, a: paire.a.id, b: paire.b.id, temps_ms: Math.round(performance.now() - debut) }));
  } catch (e) {
    for (const c of document.querySelectorAll('.carte')) c.classList.remove('choisi');
    occupe = false;
    if (e.status === 409) {
      try {
        const u = google ? 'api/suivante' : 'api/suivante?jeton=' + encodeURIComponent(jeton);
        afficher(await api(u));
        return;
      } catch (e2) { erreur(e2.message); return; }
    }
    erreur(e.message);
  }
}

for (const b of document.querySelectorAll('[data-choix]')) b.addEventListener('click', () => choisir(b.dataset.choix));
document.addEventListener('keydown', (e) => {
  if ($('#jeu').hidden || e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = { ArrowLeft: 'a', '1': 'a', ArrowRight: 'b', '2': 'b', ArrowDown: 'egal', '0': 'egal' }[e.key];
  if (k) { e.preventDefault(); choisir(k); }
});
$('#changer').addEventListener('click', async () => {
  if (google) {
    await fetch('auth/deconnexion', { method: 'POST' }).catch(() => {});
    location.reload();
    return;
  }
  localStorage.removeItem('calibrage_jeton'); jeton = null; paire = null;
  $('#pseudo').value = ''; montrer('inscription'); $('#pseudo').focus();
});
$('#f-inscription').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    jeton = (await api('api/calibreur', { pseudo: $('#pseudo').value })).jeton;
    localStorage.setItem('calibrage_jeton', jeton);
    afficher(await api('api/suivante?jeton=' + encodeURIComponent(jeton)));
  } catch (err) { erreur(err.message); }
});

(async () => {
  let moi;
  try {
    moi = await api('api/moi');
  } catch (e) {
    erreur('Serveur temporairement indisponible : ' + e.message);
    return;
  }
  if (moi.mode === 'google') {
    google = true;
    $('#changer').textContent = 'se déconnecter';
    $('#lien-stats').hidden = !(moi.roles || []).includes('lecteur');
    if (!moi.connecte) { montrer('connexion'); return; }
    $('#changer').hidden = false;
    $('#moi').textContent = moi.nom || '';
    try { afficher(await api('api/suivante')); } catch (e) { if (e.message !== 'connexion') erreur(e.message); }
    return;
  }
  if (!jeton) { montrer('inscription'); return; }
  try { afficher(await api('api/suivante?jeton=' + encodeURIComponent(jeton))); } catch (e) { if (e.message !== 'réinscription') erreur(e.message); }
})();
