/* Ce que le visiteur a déjà choisi, gardé d'une page à l'autre et au rechargement.
   Reste dans l'onglet (sessionStorage) : rien ne part sur un serveur, tout disparaît à la fermeture. */
import type { Sujet } from './sujets';

export type Reservation = { plusTard: boolean; cadeau: boolean; destinataire: string; mot: string };
type Memoire = {
  /** Sujet de la page ou de la publicité d'arrivée, pour savoir ce qui amène du monde */
  sujet?: Sujet; apercu?: string;
  champs?: Record<string, string | boolean>; confirmee?: Reservation;
};

const CLE = 'buildat';

export function lire(): Memoire {
  try { return JSON.parse(sessionStorage.getItem(CLE) ?? '{}'); } catch { return {}; }
}
export function noter(ajout: Memoire) {
  try { sessionStorage.setItem(CLE, JSON.stringify({ ...lire(), ...ajout })); } catch { /* stockage refusé : on continue sans mémoire */ }
}
