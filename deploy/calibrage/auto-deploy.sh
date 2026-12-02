#!/usr/bin/env bash
# Déploiement automatique du calibrage : lancé chaque minute par cron sur le serveur.
#   * * * * * /home/deploy/brickforge-prod/deploy/calibrage/auto-deploy.sh
# Si origin/main a avancé, met la copie de production à jour et reconstruit le conteneur.
# Un commit dont la construction échoue est noté dans .echec et n'est pas réessayé : l'ancien conteneur reste en ligne.
# Journal : /home/deploy/brickforge-deploy.log
set -uo pipefail
DEPOT="${DEPOT:-/home/deploy/brickforge-prod}"
JOURNAL="${JOURNAL:-/home/deploy/brickforge-deploy.log}"
URL="https://calibrage.claudeforge.app/api/moi"

exec 9>/tmp/brickforge-deploy.lock
flock -n 9 || exit 0
cd "$DEPOT" || exit 1
git fetch -q origin main || exit 1
avant=$(git rev-parse HEAD)
apres=$(git rev-parse origin/main)
[ "$avant" = "$apres" ] && exit 0
[ "$(cat .echec 2>/dev/null)" = "$apres" ] && exit 0

{
  echo "$(date -Is) $(git log -1 --format='%h %an : %s' "$apres")"
  git reset -q --hard "$apres"
  if (cd deploy/calibrage && docker compose up -d --build 2>&1 | tail -5; exit "${PIPESTATUS[0]}"); then
    sleep 5
    echo "$(date -Is) déployé ${apres:0:7}, $URL -> $(curl -s -o /dev/null -w '%{http_code}' "$URL")"
    rm -f .echec
  else
    echo "$(date -Is) ÉCHEC de la construction de ${apres:0:7} : on reste sur ${avant:0:7}"
    echo "$apres" > .echec
    git reset -q --hard "$avant"
  fi
} >> "$JOURNAL" 2>&1
