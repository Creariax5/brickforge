import { defineConfig } from 'astro/config';

// Site statique : chaque page est un fichier HTML, servi par nginx (deploy/site/).
export default defineConfig({
  site: 'https://buildat.fr',
  trailingSlash: 'never',
  build: { format: 'file' },
  devToolbar: { enabled: false },
});
