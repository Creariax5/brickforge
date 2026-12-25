/* Lancé après la construction : la marque LEGO ne doit être que dans le corps du texte.
   Échoue si elle est dans un titre, une question, une balise ou un attribut (Google, image, lien), ou un nom de fichier. */
import { readFileSync, readdirSync } from 'node:fs';

const fautes = [];
const pages = [];
for (const f of readdirSync('dist', { recursive: true })) {
  if (/lego/i.test(f)) fautes.push(`${f} : nom de fichier`);
  if (/\.(html|xml|txt)$/.test(f)) pages.push(f);
}
for (const f of pages) {
  const html = readFileSync(`dist/${f}`, 'utf8');
  if (!f.endsWith('.html')) { if (/lego/i.test(html)) fautes.push(f); continue; }
  for (const [bloc] of html.matchAll(/<(title|h[1-6]|summary|button|a|figcaption|strong|script)\b[^>]*>[\s\S]*?<\/\1>/gi)) {
    if (/lego/i.test(bloc)) fautes.push(`${f} : ${bloc.slice(0, 120)}`);
  }
  for (const [balise] of html.matchAll(/<[^>]*>/g)) if (/lego/i.test(balise)) fautes.push(`${f} : ${balise.slice(0, 120)}`);
}
if (fautes.length) {
  console.error(`Marque LEGO à un endroit interdit :\n- ${fautes.join('\n- ')}`);
  process.exit(1);
}
console.log(`Marque LEGO : ${pages.length} fichiers vérifiés, rien d'interdit.`);
