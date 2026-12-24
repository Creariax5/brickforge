# Site BuilDat

Le site de vente, prévu pour buildat.fr. Pages statiques avec Astro, sans framework côté navigateur.

```bash
cd apps/site
npm ci
npm run dev      # http://localhost:4321
npm run check    # types
npm run build    # dist/
```

Il faut Node 22.23.4 ou plus. Sur le serveur, qui a Node 18, passer par Docker (voir plus bas).

## Où changer quoi

| Quoi | Où |
|---|---|
| Prix, délais, vendeur, équipe, ouverture des réservations | `src/config.ts` |
| Textes propres à un animal, une voiture, une maison | `src/lib/sujets.ts` |
| Questions fréquentes | `src/lib/questions.ts` |
| Pages | `src/pages/` |
| Couleurs, polices, composants (design système, ne pas modifier ici) | `src/styles/buildat.css` |

## Version de test et ouverture

Tant que `OUVERT` vaut `false` dans `src/config.ts` : bandeau de test, valeurs à valider en pointillés, `noindex` partout,
aucun formulaire envoyé. Le passer à `true` fait échouer la construction tant que `A_COMPLETER` n'est pas vide
(vendeur, CGV, paiement, etc.).

Les formulaires sortent tous par `src/lib/envoi.ts`, vide pour l'instant. À savoir au moment de le brancher : l'aperçu
survit à un rechargement de page, mais pas le fichier de la photo. Il faudra l'envoyer dès qu'il est choisi.

L'aperçu en briques (`src/lib/briques.ts`) est une illustration calculée dans le navigateur. Il n'utilise pas `moteur/`.

## Mise en ligne

`deploy/site/` construit le site et le sert avec nginx derrière Traefik, protégé par un mot de passe.

```bash
cd deploy/site && cp .env.example .env    # remplir, chmod 600
docker compose up -d --build
```

À l'ouverture : retirer le mot de passe (middleware `buildat-acces`). `www.buildat.fr` renvoie déjà vers `buildat.fr`.
