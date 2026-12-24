import type { APIRoute } from 'astro';
import { OUVERT } from '../config';
// En test, Google doit pouvoir lire les pages pour y voir la balise noindex : on ne bloque donc pas l'exploration.
export const GET: APIRoute = ({ site }) =>
  new Response(OUVERT ? `User-agent: *\nAllow: /\n\nSitemap: ${new URL('/sitemap.xml', site)}\n` : 'User-agent: *\nAllow: /\n');
