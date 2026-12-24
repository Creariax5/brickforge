/* Vérification des formulaires : un message sous chaque champ, effacé dès qu'il est corrigé. */
export const $ = <T extends HTMLElement = HTMLInputElement>(id: string) => document.getElementById(id) as T;
export const coche = (nom: string) => document.querySelector<HTMLInputElement>(`input[name="${nom}"]:checked`)?.value;
export const plein = (id: string) => !!$(id).value.trim();
export const emailOk = (v: string) => /^[^\s@]+@[^\s@.]+(\.[^\s@.]+)*\.[^\s@.]{2,}$/.test(v.trim());

/** id du champ, valide ?, message, champ à viser s'il est différent */
export type Regle = [id: string, ok: boolean, message: string, viser?: string];

export function erreurChamp(id: string, message: string) {
  const e = $(id + '-e');
  e.hidden = !message;
  e.lastElementChild!.textContent = message;
  $(id).setAttribute('aria-invalid', String(!!message));
  $(id).setAttribute('aria-describedby', id + '-e');
}
export function verifier(regles: Regle[]) {
  for (const [id, ok, message] of regles) erreurChamp(id, ok ? '' : message);
  const faute = regles.find(r => !r[1]);
  if (faute) $(faute[3] ?? faute[0]).focus();
  return !faute;
}
export function rafraichir(regles: Regle[]) {
  for (const [id, ok] of regles) if (ok && !$(id + '-e').hidden) erreurChamp(id, '');
}
