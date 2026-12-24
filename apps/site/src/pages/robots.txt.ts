import type { APIRoute } from 'astro';
import { OUVERT } from '../config';
export const GET: APIRoute = ({ site }) =>
  new Response(OUVERT ? `User-agent: *\nAllow: /\n\nSitemap: ${new URL('/sitemap.xml', site)}\n` : 'User-agent: *\nDisallow: /\n');
