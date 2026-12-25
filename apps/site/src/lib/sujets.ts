/* Tout ce qui change selon le sujet du modèle. */
export const SUJETS = {
  animal: {
    libelle: 'Animal', option: 'Un animal', image: 'chien', ton: 'ton animal',
    titre: 'Ton animal en briques, à construire toi-même',
    alts: ['Un chien brun et blanc, assis, vu de face', 'Le même chien, reproduit en briques', 'Dessin d’un chien bien visible, en entier'],
    conseil: 'De face ou de trois quarts, avec l’animal en entier.',
    bien: 'L’animal en entier, à sa hauteur, en plein jour. De trois quarts, c’est bien aussi si on voit ses taches et ses oreilles.',
    eviter: 'Une photo sombre, floue ou coupée, ou prise de haut, qui écrase la silhouette.',
    nom: 'Prénom de l’animal (facultatif)', entier: 'où on le voit en entier',
  },
  // Illustration : toujours une voiture inventée, jamais un vrai modèle reconnaissable
  voiture: {
    libelle: 'Voiture', option: 'Une voiture', image: 'voiture', ton: 'ta voiture',
    titre: 'Ta voiture en briques, à construire toi-même',
    alts: ['Une voiture bleu-vert, vue de face', 'La même voiture, reproduite en briques', 'Dessin d’une voiture bien visible, en entier'],
    conseil: 'De face ou de trois quarts, avec la voiture en entier.',
    bien: 'La voiture en entier, en plein jour, sans rien devant. De trois quarts, on voit mieux sa ligne.',
    eviter: 'Une photo sombre, floue ou coupée, ou pleine de reflets.',
    nom: 'Son petit nom (facultatif)', entier: 'où on la voit en entier',
  },
  maison: {
    libelle: 'Maison', option: 'Une maison', image: 'maison', ton: 'ta maison',
    titre: 'Ta maison en briques, à construire toi-même',
    alts: ['Une maison claire au toit de tuiles, vue de face', 'La même maison, reproduite en briques', 'Dessin d’une maison bien visible, en entier'],
    conseil: 'De face, avec toute la façade et le toit.',
    bien: 'Toute la façade et le toit, en plein jour, sans voiture ni arbre devant.',
    eviter: 'Une photo sombre, floue ou coupée, ou prise de trop près.',
    nom: 'Son petit nom (facultatif)', entier: 'où on la voit en entier',
  },
};
export type Sujet = keyof typeof SUJETS;
export const estSujet = (v: unknown): v is Sujet => typeof v === 'string' && Object.hasOwn(SUJETS, v);
