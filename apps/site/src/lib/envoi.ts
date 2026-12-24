/* Seul point de sortie des formulaires. À brancher sur le vrai service (réservation, devis, avis).
   Tant que OUVERT vaut false dans config.ts, rien n'est envoyé, et le bandeau de test le dit. */
export type Envoi =
  | { type: 'reservation'; donnees: Record<string, unknown> }
  | { type: 'devis'; donnees: Record<string, unknown> }
  | { type: 'avis'; donnees: { frein: string; prix: string } };

export async function envoyer(_envoi: Envoi): Promise<void> {}
