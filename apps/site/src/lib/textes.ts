export function dateLimite(jours: number) {
  const d = new Date();
  d.setDate(d.getDate() + jours);
  return d.toLocaleDateString('fr-FR', { day: 'numeric', month: 'long', year: 'numeric' });
}
