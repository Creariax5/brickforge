/* Le client envoie la photo de ce qu'il veut : « libre » est le cas normal.
   Les autres sujets servent d'exemples, et aux pages et publicités qui parlent d'un seul sujet. */
export const SUJETS = {
  libre: {
    libelle: '', image: 'chien', ton: 'ta photo', visible: 'ton sujet',
    titre: 'Ta photo devient un kit de briques',
    alts: ['', '', ''],
    conseil: 'Ton sujet en entier, de face ou de trois quarts.',
    bien: 'Ton sujet en entier, en plein jour, sans rien devant. De trois quarts, on voit mieux son volume.',
    eviter: 'Une photo sombre, floue ou coupée, ou prise de trop loin.',
    entier: 'où on le voit en entier',
  },
  animal: {
    libelle: 'Animal', image: 'chien', ton: 'ton animal', visible: 'ton animal',
    titre: 'Ton animal en briques, à construire toi-même',
    alts: ['Un chien brun et blanc, assis, vu de face', 'Le même chien, reproduit en briques', 'Dessin d’un chien bien visible, en entier'],
    conseil: 'De face ou de trois quarts, avec l’animal en entier.',
    bien: 'L’animal en entier, à sa hauteur, en plein jour. De trois quarts, c’est bien aussi si on voit ses taches et ses oreilles.',
    eviter: 'Une photo sombre, floue ou coupée, ou prise de haut, qui écrase la silhouette.',
    entier: 'où on le voit en entier',
  },
  // Illustration : toujours une voiture inventée, jamais un vrai modèle reconnaissable
  voiture: {
    libelle: 'Voiture', image: 'voiture', ton: 'ta voiture', visible: 'ta voiture',
    titre: 'Ta voiture en briques, à construire toi-même',
    alts: ['Une voiture bleu-vert, vue de face', 'La même voiture, reproduite en briques', 'Dessin d’une voiture bien visible, en entier'],
    conseil: 'De face ou de trois quarts, avec la voiture en entier.',
    bien: 'La voiture en entier, en plein jour, sans rien devant. De trois quarts, on voit mieux sa ligne.',
    eviter: 'Une photo sombre, floue ou coupée, ou pleine de reflets.',
    entier: 'où on la voit en entier',
  },
  maison: {
    libelle: 'Maison', image: 'maison', ton: 'ta maison', visible: 'ta maison',
    titre: 'Ta maison en briques, à construire toi-même',
    alts: ['Une maison claire au toit de tuiles, vue de face', 'La même maison, reproduite en briques', 'Dessin d’une maison bien visible, en entier'],
    conseil: 'De face, avec toute la façade et le toit.',
    bien: 'Toute la façade et le toit, en plein jour, sans voiture ni arbre devant.',
    eviter: 'Une photo sombre, floue ou coupée, ou prise de trop près.',
    entier: 'où on la voit en entier',
  },
};
export type Sujet = keyof typeof SUJETS;
/** Les trois exemples dessinés. */
export const EXEMPLES = ['animal', 'voiture', 'maison'] as const;
export const estSujet = (v: unknown): v is Sujet => typeof v === 'string' && Object.hasOwn(SUJETS, v);
