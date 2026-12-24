/* Demande de devis entreprises. */
import { envoyer } from '../lib/envoi';
import { $, emailOk, plein, rafraichir, verifier, type Regle } from '../lib/formulaire';

const form = $<HTMLFormElement>('form-devis');
const regles = (): Regle[] => [
  ['d-nom', plein('d-nom'), 'Indiquez votre nom'],
  ['d-entreprise', plein('d-entreprise'), 'Indiquez votre entreprise'],
  ['d-email', emailOk($('d-email').value), 'Vérifiez l’adresse, par exemple nom@entreprise.fr'],
  ['d-objet', plein('d-objet'), 'Dites-nous ce que vous voulez reproduire'],
];
form.addEventListener('input', () => rafraichir(regles()));
form.addEventListener('submit', async e => {
  e.preventDefault();
  if (!verifier(regles())) return;
  await envoyer({ type: 'devis', donnees: Object.fromEntries(new FormData(form)) });
  form.hidden = true;
  $('devis-merci').hidden = false;
  $('devis-merci').focus();
});
