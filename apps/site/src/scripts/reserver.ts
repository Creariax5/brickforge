/* Formulaire de réservation. L'adresse peut préremplir : /reserver?taille=M&quand=plus-tard */
import { ACOMPTE, JOURS_PHOTO, LIVRAISON_LIMITE, PREMIERES_LIVRAISONS, TAILLES, euros, type Taille } from '../config';
import { creerApercu } from '../lib/briques';
import { envoyer } from '../lib/envoi';
import { $, coche, emailOk, erreurChamp, plein, rafraichir, verifier, type Regle } from '../lib/formulaire';
import { lire, noter } from '../lib/memoire';
import { dateLimite } from '../lib/textes';

const form = $<HTMLFormElement>('form-reserver');
const champs = [...form.querySelectorAll<HTMLInputElement>('input:not([type=file]), select, textarea')];
const estCase = (c: HTMLInputElement) => c.type === 'radio' || c.type === 'checkbox';
let calcul = 0;
let photo: File | null = null;

/* Reprend ce qui était rempli avant un rechargement, puis ce que demande l'adresse. */
const memoire = lire();
for (const c of champs) {
  const v = memoire.champs?.[c.id];
  if (typeof v === 'boolean') c.checked = v; else if (v !== undefined) c.value = v;
}
const adresse = new URLSearchParams(location.search);
const taille = adresse.get('taille');
if (taille && Object.hasOwn(TAILLES, taille)) $('taille').value = taille;
if (adresse.get('quand') === 'plus-tard') $('photo-plus-tard').checked = true;
else if (memoire.apercu) $('photo-maintenant').checked = true;
if (location.search) history.replaceState(null, '', location.pathname);

const plusTard = () => coche('quand') === 'plus-tard';
const cadeau = () => coche('pour') === 'cadeau';

function maj() {
  const { apercu } = lire(), t = $('taille').value as Taille, { prix, pieces } = TAILLES[t];
  $('reserver-titre').textContent = plusTard() ? 'Réserve maintenant, envoie la photo plus tard' : 'Réserve ton kit';
  $('r-kit').textContent = `Kit taille ${t}, environ ${pieces} pièces`;
  $('r-prix').textContent = `${euros(prix)} TTC`;
  $('r-reste').textContent = euros(prix - ACOMPTE);
  $('bloc-photo').hidden = plusTard();
  $('bloc-cadeau').hidden = $('r-cadeau').hidden = !cadeau();
  // Cadeau sans photo : c'est la personne qui le reçoit qui choisit
  $('bloc-modele').hidden = cadeau() && plusTard();
  $('photo-libelle').textContent = apercu ? 'Changer de photo' : 'Choisir ma photo';
  if (!calcul) { $('photo-ok').hidden = !apercu; $('photo-ok').textContent = 'Photo choisie'; }
  $('r-livraison').textContent = plusTard()
    ? `Photo à envoyer avant le ${dateLimite(JOURS_PHOTO)}. Livraison 3 à 4 semaines après la validation et le paiement du reste, et pas avant ${PREMIERES_LIVRAISONS}.`
    : `Livraison au plus tard le ${LIVRAISON_LIMITE}.`;
  const image = $<HTMLImageElement>('r-image');
  image.hidden = plusTard() || !apercu;
  if (apercu) image.src = apercu;
}

const regles = (): Regle[] => [
  ['photo-maintenant', plusTard() || !!lire().apercu, 'Choisis ta photo, ou coche « Je l’enverrai plus tard »', 'fichier-3'],
  ['prenom', plein('prenom'), 'Il manque ton prénom'],
  ['email', emailOk($('email').value), 'Vérifie l’adresse, par exemple prenom@exemple.fr'],
  ['cgv', $('cgv').checked, 'Il faut accepter les conditions pour réserver'],
];

for (const type of ['input', 'change']) form.addEventListener(type, () => {
  noter({ champs: Object.fromEntries(champs.map(c => [c.id, estCase(c) ? c.checked : c.value])) });
  maj();
  rafraichir(regles());
});

$('fichier-3').addEventListener('change', async () => {
  const f = $('fichier-3').files?.[0];
  $('fichier-3').value = '';
  if (!f) return;
  const moi = ++calcul;
  photo = null;
  noter({ apercu: undefined });
  $('photo-ok').hidden = false; $('photo-ok').textContent = 'On empile les briques…';
  const r = await creerApercu(f, 'libre');
  if (moi !== calcul) return;
  calcul = 0;
  if (r.ok) { photo = f; noter({ apercu: r.image }); }
  erreurChamp('photo-maintenant', r.ok ? '' : `${r.titre}. ${r.texte}`);
  maj();
});

form.addEventListener('submit', async e => {
  e.preventDefault();
  if (!verifier(regles())) return;
  await envoyer({ type: 'reservation', donnees: { ...Object.fromEntries(champs.map(c => [c.id, estCase(c) ? c.checked : c.value])), photo, origine: lire().sujet ?? 'accueil' } });
  noter({
    apercu: undefined, champs: undefined,
    confirmee: { plusTard: plusTard(), cadeau: cadeau(), destinataire: $('destinataire').value.trim(), mot: $('mot').value.trim() },
  });
  location.href = '/reserver/merci';
});

maj();
