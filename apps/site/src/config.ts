/* Réglages du site. Prix, délais et identité ne s'écrivent qu'ici. */

export const NOM = 'BuilDat';

/**
 * false : version de test. Bandeau, valeurs à valider en pointillés, caché de Google, rien n'est envoyé ni payé.
 * true  : réservations ouvertes. La construction du site échoue tant que A_COMPLETER n'est pas vide.
 */
export const OUVERT: boolean = false;

export const ACOMPTE = 20;
export const TAILLES = {
  S: { prix: 99, pieces: '300', briques: 3, aValider: true, contenu: 'Briques, notice imprimée, boîte' },
  M: { prix: 149, pieces: '700', briques: 7, aValider: false, contenu: 'Briques, notice imprimée, boîte' },
  L: { prix: 249, pieces: '1 500', briques: 15, aValider: true, contenu: 'Briques, notice imprimée, boîte, socle et vitrine' },
} as const;
export type Taille = keyof typeof TAILLES;

export const JOURS_PHOTO = 60;
export const RETOUCHES = 2;
export const PREMIERES_LIVRAISONS = 'avril 2027';
export const LIVRAISON_LIMITE = '30 avril 2027';

/**
 * Marque LEGO : seulement ces deux phrases, dans le corps du texte, l'une près de l'autre, sans mise en avant.
 * Jamais dans un titre, une adresse, une bannière, une image ou une publicité (vérifié par scripts/verifier-marque.mjs).
 */
export const COMPATIBILITE = () => `Pièces ${av('de marque Gobricks')}, compatibles avec les briques LEGO®.`;
export const INDEPENDANCE = `LEGO® est une marque du groupe LEGO, qui ne sponsorise, n’autorise ni n’approuve ce site. ${NOM} n’a aucun lien avec le groupe LEGO.`;

/** Identité du vendeur, obligatoire avant d'encaisser. null = pas encore connu. */
export const VENDEUR: Record<string, string | null> = {
  'Nom ou société': 'Florian DEMARTINI',
  // Adresse provisoire
  Adresse: '469 chemin du Collet de la Desse, 06510 Carros, France',
  SIREN: null,
  // Email et téléphone provisoires : à remplacer par une adresse @buildat.fr et un numéro dédié
  Email: 'buildat.fr@gmail.com',
  Téléphone: '06 50 16 63 16',
  'Responsable de la publication': 'Florian DEMARTINI',
};

/** Prénoms et rôles, avec l'accord de chacun. */
export const EQUIPE: { prenom: string; role: string }[] = [];

export const RESEAUX = {
  Instagram: { nom: '@buildat.fr', url: 'https://www.instagram.com/buildat.fr/' },
  TikTok: { nom: '@buildat', url: 'https://www.tiktok.com/@buildat' },
};

/** Ce qui n'existe pas encore. Retirer une ligne quand la partie est faite et vérifiée. */
const CHANTIERS = [
  'paiement de l’acompte et envoi des formulaires (src/lib/envoi.ts)',
  'conditions générales de vente complétées et publiées (src/pages/cgv.astro)',
  'annulation en ligne d’une réservation',
  'politique de confidentialité à jour avec l’envoi des photos',
  'âge conseillé (src/lib/questions.ts)',
];
export const A_COMPLETER = [
  ...Object.entries(VENDEUR).filter(([, v]) => !v).map(([k]) => `vendeur : ${k}`),
  ...(EQUIPE.length ? [] : ['équipe : prénoms et rôles']),
  ...CHANTIERS,
];
if (OUVERT && A_COMPLETER.length) {
  throw new Error(`Impossible d'ouvrir les réservations, il manque :\n- ${A_COMPLETER.join('\n- ')}`);
}

export const euros = (n: number) => `${n}\u00a0€`;
/** Marque une valeur pas encore validée. Sans effet une fois le site ouvert. */
export const av = (texte: string) => (OUVERT ? texte : `<span class="av">${texte}</span>`);
