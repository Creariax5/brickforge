#!/usr/bin/env bash
# Déploiement atomique de Brick Forge Lab sur le VPS (appelé par GitHub Actions CI)
set -euo pipefail

APP_DIR="${LAB_DIR:-/home/deploy/brickforge-lab}"
BRANCH="${1:-florian/train-vlm-local}"
LOCK_FILE="${APP_DIR}/.deploy-lab.lock"

exec 9>"$LOCK_FILE"
flock -w 120 9

cd "$APP_DIR"
OLD_REQ_HASH="$(sha256sum deploy/lab/requirements-lab.txt 2>/dev/null | awk '{print $1}' || true)"

git fetch --prune origin "$BRANCH"
git checkout -B "$BRANCH" "origin/$BRANCH"
git reset --hard "origin/$BRANCH"

NEW_REQ_HASH="$(sha256sum deploy/lab/requirements-lab.txt 2>/dev/null | awk '{print $1}' || true)"
if [ ! -d "$APP_DIR/.venv" ]; then
  python3 -m venv "$APP_DIR/.venv"
  "$APP_DIR/.venv/bin/pip" install --upgrade pip
  "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/deploy/lab/requirements-lab.txt"
  "$APP_DIR/.venv/bin/pip" install --no-deps -e "$APP_DIR"
elif [ "$OLD_REQ_HASH" != "$NEW_REQ_HASH" ]; then
  "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/deploy/lab/requirements-lab.txt"
  "$APP_DIR/.venv/bin/pip" install --no-deps -e "$APP_DIR"
fi

# Redémarre le service systemd utilisateur
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
systemctl --user daemon-reload
systemctl --user restart brickforge-lab.service

# Vérification santé locale + HTTPS
for i in 1 2 3 4 5 6 7 8 9 10; do
  if curl -fsS "http://172.22.0.1:8190/api/overview" >/dev/null 2>&1; then
    echo "✅ brickforge-lab local OK (rev $(git rev-parse --short HEAD))"
    exit 0
  fi
  sleep 1
done

echo "❌ brickforge-lab n'a pas répondu sur 172.22.0.1:8190"
journalctl --user -u brickforge-lab.service -n 30 --no-pager || true
exit 1
