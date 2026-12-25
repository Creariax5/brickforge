/* Questions fréquentes, regroupées par page. Les réponses acceptent du HTML. */
import { av, COMPATIBILITE, INDEPENDANCE, JOURS_PHOTO, PREMIERES_LIVRAISONS } from '../config';

export type Question = { q: string; r: string };

const Q = {
  quoi: { q: 'Qu’est-ce que je peux faire reproduire ?', r: 'Ce que tu veux, du moment qu’on le voit bien sur ta photo : un animal, une voiture, une maison, un bateau, un instrument, un objet qui compte pour toi. Si ton idée ne peut pas tenir debout en briques, on te le dit et on te rembourse.' },
  briques: { q: 'Quelles briques utilisez-vous ?', r: `Des briques neuves. ${COMPATIBILITE} ${INDEPENDANCE}` },
  ressemblant: { q: 'Est-ce que ce sera vraiment ressemblant ?', r: 'On travaille la silhouette, les couleurs et les détails qui le rendent unique : les taches d’un chien, la ligne d’une voiture, les fenêtres d’une maison. Des briques ne rendent pas chaque détail, c’est pourquoi tu vois et valides le modèle en 3D avant de payer le reste.' },
  ressemblantAnimal: { q: 'Est-ce que ça ressemblera vraiment à mon animal ?', r: 'On travaille surtout ce qui le rend unique : ses taches, ses oreilles et sa posture. Des briques ne rendent pas chaque poil, c’est pourquoi tu vois et valides le modèle en 3D avant de payer le reste.' },
  quand: { q: 'Quand vais-je le recevoir ?', r: `Les premières livraisons sont prévues en ${av(PREMIERES_LIVRAISONS)}. Ensuite, compte 3 à 4 semaines après ta validation et le paiement du reste. En cas de retard, on te prévient et tu peux demander un remboursement.` },
  offrir: { q: 'Je veux l’offrir, c’est possible ?', r: 'Oui, même au dernier moment. Juste après ta réservation, tu reçois une carte cadeau à imprimer. La personne valide son modèle, et peut choisir sa photo si tu ne l’as pas. Le reste à payer t’est demandé à toi, jamais à elle.' },
  sansPhoto: { q: 'Je n’ai pas encore de bonne photo. Je peux réserver quand même ?', r: `Oui. Tu as ${av(`${JOURS_PHOTO} jours`)} pour nous l’envoyer, et on te le rappelle par email. Passé ce délai, on annule et on te rembourse ton acompte.` },
  logo: { q: 'Ma voiture aura son logo ?', r: 'Non. On dessine une version stylisée, dans sa couleur, sans logo, sans calandre de marque ni nom de modèle. La plaque d’immatriculation n’apparaît pas non plus.' },
  proprietaire: { q: 'Je peux envoyer la photo de n’importe quelle maison ?', r: 'Oui, si c’est la tienne ou si son propriétaire est d’accord. Le numéro et le nom de la rue n’apparaissent pas sur le modèle. Si tu veux, cache-les aussi sur ta photo. Si la maison a une architecture très originale, il faut aussi l’accord de son architecte.' },
  refus: { q: 'Y a-t-il des modèles que vous refusez ?', r: 'Oui : les personnages connus de films, de jeux ou de dessins animés, les logos, les œuvres d’art et les photos que tu n’as pas le droit d’utiliser. Si on refuse ta commande, on te rembourse tout ce que tu as payé.' },
  souvenir: { q: 'Mon animal n’est plus là. Pouvez-vous le faire à partir d’anciennes photos ?', r: 'Oui, si on le voit bien. Envoie-nous toutes celles que tu as, on te dira honnêtement ce qu’on peut en faire.' },
  piece: { q: 'Et s’il manque une pièce ?', r: 'On te la renvoie gratuitement.' },
  enfants: { q: 'C’est adapté aux enfants ?', r: `Le kit contient de petites pièces et ne convient pas aux moins de 3 ans. ${av('Âge conseillé à fixer')}.` },
  photo: { q: 'Que faites-vous de ma photo ?', r: 'Elle sert à créer ton aperçu et ton modèle. On ne la publie jamais sans ton accord. L’aperçu est calculé sur ton appareil. <a href="/confidentialite">En savoir plus</a>' },
} satisfies Record<string, Question>;

export const QUESTIONS = {
  accueil: [Q.quoi, Q.ressemblant, Q.briques, Q.quand, Q.offrir, Q.sansPhoto, Q.logo, Q.proprietaire, Q.refus, Q.piece, Q.enfants, Q.photo],
  animal: [Q.ressemblantAnimal, Q.souvenir, Q.quand, Q.offrir, Q.sansPhoto, Q.briques, Q.enfants, Q.photo],
  etapes: [Q.sansPhoto, Q.offrir, Q.photo],
};
