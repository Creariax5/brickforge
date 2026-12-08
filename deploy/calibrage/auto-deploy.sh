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

cd "$DEPOT" || exit 1
exec 9>"$DEPOT/.deploy.lock"
flock -n 9 || exit 0
git fetch -q origin main || exit 1
avant=$(git rev-parse HEAD)
apres=$(git rev-parse origin/main)
[ "$avant" = "$apres" ] && exit 0
[ "$(cat .echec 2>/dev/null)" = "$apres" ] && exit 0

{
  echo "$(date -Is) $(git log -1 --format='%h %an : %s' "$apres")"
  if git diff --quiet "$avant" "$apres" -- apps/calibrage deploy/calibrage; then
    git reset -q --hard "$apres"
    echo "$(date -Is) aucun changement dans calibrage (${apres:0:7}), pas de reconstruction"
    rm -f .echec
    exit 0
  fi
  git reset -q --hard "$apres"
  if (cd deploy/calibrage && docker compose up -d --build 2>&1 | tail -5; exit "${PIPESTATUS[0]}"); then
    code="000"
    for _ in 1 2 3 4 5; do
      sleep 3
      code=$(curl -s --max-time 10 -o /dev/null -w '%{http_code}' "$URL" || true)
      [ "$code" = "200" ] && break
    done
    if [ "$code" = "200" ]; then
      echo "$(date -Is) déployé ${apres:0:7}, $URL -> $code"
      rm -f .echec
    else
      echo "$(date -Is) ÉCHEC santé ${apres:0:7} ($URL -> $code) : retour sur ${avant:0:7}"
      echo "$apres" > .echec
      git reset -q --hard "$avant"
      (cd deploy/calibrage && docker compose up -d --build 2>&1 | tail -5) || true
    fi
  else
    echo "$(date -Is) ÉCHEC de la construction de ${apres:0:7} : on reste sur ${avant:0:7}"
    echo "$apres" > .echec
    git reset -q --hard "$avant"
  fi
} >> "$JOURNAL" 2>&1
