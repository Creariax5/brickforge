/* Confirmation. Sans réservation faite dans cet onglet, la page renvoie au formulaire. */
import { ACOMPTE, JOURS_PHOTO, euros } from '../config';
import { $ } from '../lib/formulaire';
import { lire } from '../lib/memoire';
import { SUJETS } from '../lib/sujets';
import { dateLimite, deNom } from '../lib/textes';

const r = lire().confirmee;
if (!r) location.replace('/reserver');
else {
  const limite = dateLimite(JOURS_PHOTO), pour = deNom(r.nom || SUJETS[r.sujet].ton);
  $('merci-titre').textContent = r.plusTard ? 'C’est réservé ! Il ne manque que la photo' : 'C’est réservé !';
  $('merci-texte').textContent = r.plusTard
    ? `Tu peux l’envoyer dès que tu l’as, avant le ${limite}.`
    : `On a bien reçu tes ${euros(ACOMPTE)}. Un email de confirmation arrive. Prochaine étape : on dessine le modèle ${pour} et on ${r.cadeau ? 'l’envoie en 3D à la personne qui reçoit le cadeau' : 'te l’envoie en 3D'}.`;
  if (r.cadeau) {
    const debut = r.destinataire ? `${r.destinataire}, ` : '';
    const texte = r.plusTard
      ? `${debut}ton animal, ta voiture ou ta maison va devenir un modèle en briques. Choisis ta plus belle photo et envoie-la avant le ${limite}. On dessine le modèle, tu le valides en 3D, puis tu reçois le kit à construire.`
      : `${debut}une photo choisie pour toi va devenir un modèle en briques. On le dessine, tu le valides en 3D, puis tu reçois le kit à construire.`;
    $('carte-texte').textContent = texte[0].toUpperCase() + texte.slice(1);
    $('carte-mot').textContent = r.mot;
    $('merci-cadeau').hidden = false;
  }
  $('vue-merci').hidden = false;
  $('merci-titre').focus();
}
