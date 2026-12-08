#!/bin/bash
# Recopie l'état de l'apprentissage (Mac Studio → ici) toutes les 20 s, tant que le calcul tourne là-bas.
cd "$(dirname "$0")/.." || exit 1
S="ssh -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=10 -i $HOME/.ssh/id_ed25519"
[ -f .brickforge.local ] && . ./.brickforge.local
M=${BRICKFORGE_REMOTE:?définir BRICKFORGE_REMOTE dans .brickforge.local}
mkdir -p data/brickheadz/fill_train
fails=0
while true; do
  if rsync -az -e "$S" --include status.json --include 'models/***' --include train.log --exclude '*' \
    "$M:brickforge-fill/data/brickheadz/fill_train/" data/brickheadz/fill_train/; then
    fails=0
    grep -q '"stage": "termin' data/brickheadz/fill_train/status.json 2>/dev/null && exit 0
  else
    fails=$((fails + 1))
    echo "[sync_fill_train] échec rsync ($fails/10)" >&2
    [ "$fails" -ge 10 ] && exit 1
  fi
  sleep 20
done
