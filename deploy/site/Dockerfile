# Site BuilDat. Construit depuis la racine du dépôt (voir docker-compose.yml).
FROM node:24.24.0-alpine AS construction
WORKDIR /site
ENV ASTRO_TELEMETRY_DISABLED=1
COPY apps/site/package.json apps/site/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY apps/site/ ./
RUN npm run build

FROM nginx:alpine
COPY deploy/site/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=construction /site/dist /usr/share/nginx/html
EXPOSE 80
