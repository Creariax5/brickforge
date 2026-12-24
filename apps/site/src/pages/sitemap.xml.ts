import type { APIRoute } from 'astro';
/* Pages à montrer à Google. Ajouter ici chaque nouvelle page publique. */
const PAGES = ['/', '/animal-en-briques', '/entreprises', '/comment-ca-marche', '/a-propos'];
export const GET: APIRoute = ({ site }) => new Response(
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${PAGES.map(p => `  <url><loc>${new URL(p, site)}</loc></url>`).join('\n')}\n</urlset>\n`,
  { headers: { 'Content-Type': 'application/xml' } });
