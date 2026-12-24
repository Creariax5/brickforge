/* Questions fréquentes, regroupées par page. Les réponses acceptent du HTML. */
import { av, JOURS_PHOTO, NOM, PREMIERES_LIVRAISONS } from '../config';

export type Question = { q: string; r: string };

const Q = {
  briques: { q: 'Quelles briques utilisez-vous ?', r: `Des briques neuves, compatibles avec les briques de construction standard. ${NOM} est une marque indépendante.` },
  ressemblant: { q: 'Est-ce que ce sera vraiment ressemblant ?', r: 'Pour un animal, on travaille les taches, les oreilles et la posture. Pour une voiture, la ligne et la couleur. Pour une maison, la façade, le toit et les ouvertures. Des briques ne rendent pas chaque détail, c’est pourquoi tu vois et valides le modèle en 3D avant de payer le reste.' },
  ressemblantAnimal: { q: 'Est-ce que ça ressemblera vraiment à mon animal ?', r: 'On travaille surtout ce qui le rend unique : ses taches, ses oreilles et sa posture. Des briques ne rendent pas chaque poil, c’est pourquoi tu vois et valides le modèle en 3D avant de payer le reste.' },
  quand: { q: 'Quand vais-je le recevoir ?', r: `Les premières livraisons sont prévues en ${av(PREMIERES_LIVRAISONS)}. Ensuite, compte 3 à 4 semaines après ta validation et le paiement du reste. En cas de retard, on te prévient et tu peux demander un remboursement.` },
  offrir: { q: 'Je veux l’offrir, c’est possible ?', r: 'Oui, même au dernier moment. Juste après ta réservation, tu reçois une carte cadeau à imprimer. La personne valide son modèle, et peut choisir sa photo si tu ne l’as pas. Le reste à payer t’est demandé à toi, jamais à elle.' },
  sansPhoto: { q: 'Je n’ai pas encore de bonne photo. Je peux réserver quand même ?', r: `Oui. Tu as ${av(`${JOURS_PHOTO} jours`)} pour nous l’envoyer, et on te le rappelle par email. Passé ce délai, on annule et on te rembourse ton acompte.` },
  logo: { q: 'Ma voiture aura son logo ?', r: 'Non. On reproduit sa ligne et sa couleur, sans logo ni nom de marque. La plaque d’immatriculation n’apparaît pas non plus.' },
  proprietaire: { q: 'Je peux envoyer la photo de n’importe quelle maison ?', r: 'Oui, si c’est la tienne ou si son propriétaire est d’accord. Le numéro et le nom de la rue n’apparaissent pas sur le modèle. Si tu veux, cache-les aussi sur ta photo.' },
  souvenir: { q: 'Mon animal n’est plus là. Pouvez-vous le faire à partir d’anciennes photos ?', r: 'Oui, si on le voit bien. Envoie-nous toutes celles que tu as, on te dira honnêtement ce qu’on peut en faire.' },
  piece: { q: 'Et s’il manque une pièce ?', r: 'On te la renvoie gratuitement.' },
  enfants: { q: 'C’est adapté aux enfants ?', r: `Le kit contient de petites pièces et ne convient pas aux moins de 3 ans. ${av('Âge conseillé à fixer')}.` },
  photo: { q: 'Que faites-vous de ma photo ?', r: 'Elle sert à créer ton aperçu et ton modèle. On ne la publie jamais sans ton accord. L’aperçu est calculé sur ton appareil. <a href="/confidentialite">En savoir plus</a>' },
} satisfies Record<string, Question>;

export const QUESTIONS = {
  accueil: [Q.briques, Q.ressemblant, Q.quand, Q.offrir, Q.sansPhoto, Q.logo, Q.proprietaire, Q.piece, Q.enfants, Q.photo],
  animal: [Q.ressemblantAnimal, Q.souvenir, Q.quand, Q.offrir, Q.sansPhoto, Q.briques, Q.enfants, Q.photo],
  etapes: [Q.sansPhoto, Q.offrir, Q.photo],
};
