/* Pages de vente : choix du sujet, envoi de la photo, aperçu en briques, barre du bas. */
import { creerApercu } from '../lib/briques';
import { envoyer } from '../lib/envoi';
import { $, coche } from '../lib/formulaire';
import { lire, noter } from '../lib/memoire';
import { SUJETS, estSujet, type Sujet } from '../lib/sujets';

let sujet = $('apercu').dataset.sujet as Sujet;
let exemple: Sujet = 'animal';
let essai = 0;
let urlPhoto = '';

/* Change les dessins d'exemple, sans rien imposer au visiteur. */
function montrerExemple(nom: Sujet) {
  exemple = nom;
  const s = SUJETS[nom];
  document.querySelectorAll<HTMLInputElement>(`.sujets input[value="${nom}"]`).forEach(r => { r.checked = true; });
  const [photo, briques, bon] = s.alts;
  const images: Record<string, [string, string]> = {
    photo: ['photo', photo], briques: ['briques', briques], bon: ['photo', bon], mauvais: ['photo', 'Le même dessin, sombre, flou et coupé'],
  };
  document.querySelectorAll<HTMLImageElement>('[data-img]').forEach(i => {
    const [fichier, alt] = images[i.dataset.img!];
    i.src = `/images/${s.image}-${fichier}.svg`; i.alt = alt;
  });
}

/* Une fois l'aperçu prêt, l'en-tête et la barre du bas proposent de réserver. */
function majSuite() {
  const pret = !!lire().apercu;
  document.querySelectorAll<HTMLAnchorElement>('[data-suite]').forEach(a => {
    a.href = pret ? '/reserver' : '#apercu';
    a.textContent = pret ? 'Réserver mon kit' : 'Envoyer ma photo';
  });
}

/* La barre apparaît sous le premier écran, et s'efface dans la section d'envoi où elle ne servirait à rien. */
function majBarre() {
  const zone = $('apercu').getBoundingClientRect();
  $('barre').hidden = $('cta-accueil').getBoundingClientRect().bottom > 0 || (zone.top < innerHeight * .6 && zone.bottom > innerHeight * .4);
}

function etat(nom: 'depot' | 'calcul' | 'erreur' | 'resultat') {
  for (const n of ['depot', 'calcul', 'erreur', 'resultat']) $('etat-' + n).hidden = n !== nom;
  $('saisie').hidden = nom === 'resultat';
  majSuite();
  majBarre();
}

async function traiter(blob: Blob, estExemple = false) {
  const moi = ++essai;
  noter({ apercu: undefined });
  etat('calcul');
  const calcul = creerApercu(blob, sujet, estExemple);
  const briques = [...$('pose').children];
  briques.forEach(b => b.classList.remove('est-pose'));
  for (const b of briques) { b.classList.add('est-pose'); await new Promise(r => setTimeout(r, 130)); }
  const r = await calcul;
  if (moi !== essai) return;
  if (!r.ok) {
    $('erreur-titre').textContent = r.titre;
    $('erreur-texte').textContent = r.texte;
    return etat('erreur');
  }
  if (urlPhoto) URL.revokeObjectURL(urlPhoto);
  urlPhoto = URL.createObjectURL(blob);
  $<HTMLImageElement>('photo-client').src = urlPhoto;
  $<HTMLImageElement>('photo-briques').src = r.image;
  // L'exemple n'est pas la photo du visiteur : on ne la reprend pas dans la réservation
  if (!estExemple) noter({ apercu: r.image });
  etat('resultat');
  $('resultat-titre').focus({ preventScroll: true });
  $('apercu').scrollIntoView();
}

for (const id of ['fichier', 'fichier-2']) {
  $(id).addEventListener('change', () => { const f = $(id).files?.[0]; if (f) traiter(f); $(id).value = ''; });
}
const zone = $('etat-depot');
zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('est-survol'); });
zone.addEventListener('dragleave', e => { if (!zone.contains(e.relatedTarget as Node)) zone.classList.remove('est-survol'); });
zone.addEventListener('drop', e => {
  e.preventDefault(); zone.classList.remove('est-survol');
  const f = e.dataTransfer?.files[0];
  if (f) traiter(f);
});
$('exemple').addEventListener('click', async () => {
  const r = await fetch(`/images/${SUJETS[exemple].image}-photo.svg`).catch(() => null);
  if (r?.ok) traiter(await r.blob(), true);
});
$('autre-photo').addEventListener('click', () => { noter({ apercu: undefined }); etat('depot'); $('fichier').focus({ preventScroll: true }); $('apercu').scrollIntoView(); });

document.querySelectorAll<HTMLInputElement>('.sujets input').forEach(r => r.addEventListener('change', () => montrerExemple(r.value as Sujet)));

/* Liens de publicité : /#animal, /#voiture ou /#maison ouvrent la page sur le bon sujet. */
function lireAdresse() {
  const nom = location.hash.slice(1);
  if (!estSujet(nom) || nom === 'libre' || !document.querySelector('.sujets')) return;
  const s = SUJETS[nom];
  sujet = nom;
  noter({ sujet });
  $('titre-accueil').textContent = s.titre;
  $('resultat-titre').textContent = `Voilà ${s.ton}, version briques`;
  document.querySelectorAll<HTMLElement>('[data-txt]').forEach(p => { p.textContent = s[p.dataset.txt as 'conseil' | 'bien' | 'eviter']; });
  montrerExemple(nom);
}
addEventListener('hashchange', lireAdresse);
addEventListener('scroll', majBarre, { passive: true });
addEventListener('resize', majBarre);

/* Pourquoi tu pars, prix juste */
const avis = $<HTMLFormElement>('form-avis');
avis.addEventListener('change', () => { $('avis-prix').hidden = !coche('frein'); $<HTMLButtonElement>('avis-envoi').disabled = !coche('juste'); });
avis.addEventListener('submit', async e => {
  e.preventDefault();
  await envoyer({ type: 'avis', donnees: { frein: coche('frein')!, prix: coche('juste')! } });
  avis.hidden = true;
  $('avis-merci').hidden = false;
});

if (sujet !== 'libre') noter({ sujet });
lireAdresse();
majSuite();
majBarre();
