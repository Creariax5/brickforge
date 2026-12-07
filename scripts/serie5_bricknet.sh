#!/usr/bin/env bash
# Série 5 ciblée (Copilote Spatial sur BrickNet humain, ~7 h sur Mac Studio) :
# - Corrige les deux biais de la Série 4 : quart.json (rotation O: corrigée) et sauvegarde dernier.pt / --val dédié.
# - Teste 4 questions nettes :
#   1. Effet du correctif quart.json seul (e0_omr_fix, 2 graines)
#   2. Pré-entraînement sur vrais modèles humains BrickNet (sft + pt >= 30p, ~2 M questions) → OMR (17M, 2 graines)
#   3. Passage à 42M sur BrickNet humain → OMR (e2_bn_moyen)
#   4. Spécialisation sur ~1 800 vrais BrickHeadz (BrickNet sft + pt + OMR) avec validation BrickHeadz dédiée (--val)
# - Termine par l'analyse appariée 3 000 questions (dont les 402 questions BrickHeadz du test OMR).

set +e
cd ~/brickforge-copilote || exit 1

PY=~/hunyuan/env/bin/python
BNPY=~/bnvenv/bin/python
JEU=data/copilote/jeu2
AUG=data/copilote/jeu2_aug
BN=data/copilote/bricknet
OUT=data/copilote/serie5
RES=serie5_resultats.txt

mkdir -p "$OUT" logs_s5 "$BN"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RES"
}

run_train() {
  local nom="$1"; shift
  if [ -f "$OUT/$nom/resultats.json" ]; then
    log "SKIP $nom (déjà fini)"
    return 0
  fi
  local prev="" arg
  for arg in "$@"; do
    if [ "$prev" = "--init" ] && [ ! -f "$arg" ]; then
      log "ERREUR $nom : checkpoint --init absent ($arg)"
      return 1
    fi
    prev="$arg"
  done
  log "START $nom ($*)"
  PYTHONWARNINGS=ignore "$PY" -u -m brickforge.copilote.variantes \
    --nom "$nom" --jeu "$JEU" --sortie "$OUT" "$@" \
    > "logs_s5/${nom}.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -f "$OUT/$nom/resultats.json" ]; then
    grep "^RESULTAT " "logs_s5/${nom}.log" | tail -1 >> "$RES"
    log "OK $nom"
  else
    log "ERREUR $nom (code $rc)"
  fi
}

log "=== DEBUT SERIE 5 BRICKNET ==="
cp brickforge/copilote/variantes.py brickforge/copilote/variantes_s5.py

# Phase 0 : décompression + conversion BrickNet sur les 10 cœurs du Mac Studio (idempotent)
for g in sft pt; do
  if [ ! -f "$BN/${g}.npz" ] && [ -f "$BN/${g}.npz.xz" ]; then
    log "PHASE 0 : décompression ${g}.npz.xz"
    "$BNPY" -c "import lzma, shutil; shutil.copyfileobj(lzma.open('$BN/${g}.npz.xz','rb'), open('$BN/${g}.npz','wb'))"
  fi
done
if [ ! -f "$BN/bn_bh_pt.npy" ]; then
  log "PHASE 0a : conversion BrickHeadz pt (>=4x 22885, 60-260p)"
  PYTHONWARNINGS=ignore "$BNPY" -u -m brickforge.copilote.bricknet_conv \
    --npz "$BN/pt.npz" --min-22885 4 --min-pieces 60 --max-pieces 260 \
    --sortie "$BN/bn_bh_pt.npy" --proc 10 --bloc 20 \
    > logs_s5/phase0_bh_pt.log 2>&1
  grep "^CONV " logs_s5/phase0_bh_pt.log | tail -1 >> "$RES"
fi
if [ ! -f "$BN/bn_sft_20k.npy" ]; then
  log "PHASE 0b : conversion BrickNet sft (20 000 modèles >= 15p)"
  PYTHONWARNINGS=ignore "$BNPY" -u -m brickforge.copilote.bricknet_conv \
    --npz "$BN/sft.npz" --min-pieces 15 --max-pieces 100 --n 20000 \
    --sortie "$BN/bn_sft_20k.npy" --proc 10 --bloc 50 \
    > logs_s5/phase0_sft.log 2>&1
  grep "^CONV " logs_s5/phase0_sft.log | tail -1 >> "$RES"
fi
if [ ! -f "$BN/bn_pt_10k.npy" ]; then
  log "PHASE 0c : conversion BrickNet pt (10 000 modèles 30-200p)"
  PYTHONWARNINGS=ignore "$BNPY" -u -m brickforge.copilote.bricknet_conv \
    --npz "$BN/pt.npz" --min-pieces 30 --max-pieces 200 --n 10000 \
    --sortie "$BN/bn_pt_10k.npy" --proc 10 --bloc 40 \
    > logs_s5/phase0_pt.log 2>&1
  grep "^CONV " logs_s5/phase0_pt.log | tail -1 >> "$RES"
fi

OMR="$JEU/train.npy"
BN_ALL="$BN/bn_sft_20k.npy,$BN/bn_pt_10k.npy"
BH_TRAIN="$BN/bn_bh_sft_train.npy,$BN/bn_bh_pt.npy,$AUG/train_bh.npy"
BH_VAL="$BN/bn_bh_sft_val.npy"

# 1. Témoin OMR avec quart.json corrigé (17M, 2 graines × 40 min)
log "=== PHASE 1 : TEMOIN OMR + QUART.JSON CORRIGE ==="
run_train e0_omr_fix_g0 --variante s4_base --train "$OMR" --minutes 40 --graine 0
run_train e0_omr_fix_g1 --variante s4_base --train "$OMR" --minutes 40 --graine 1

# 2. Pré-entraînement BrickNet humain 17M (90 min, sauvé en dernier.pt) → affinage OMR (2 graines × 40 min)
log "=== PHASE 2 : PRE-ENTRAINEMENT BRICKNET 17M -> OMR ==="
run_train e1_bn_pre_17m --variante s4_base --train "$BN_ALL" --minutes 90 --graine 0 --pas-test
run_train e1_bn_omr_g0 --variante s4_base --train "$OMR" --init "$OUT/e1_bn_pre_17m/dernier.pt" --minutes 40 --lr 2e-4 --graine 0
run_train e1_bn_omr_g1 --variante s4_base --train "$OMR" --init "$OUT/e1_bn_pre_17m/dernier.pt" --minutes 40 --lr 2e-4 --graine 1

# 3. Passage à 42M sur BrickNet humain (120 min, dernier.pt) → affinage OMR (60 min)
log "=== PHASE 3 : PRE-ENTRAINEMENT BRICKNET 42M -> OMR ==="
run_train e2_bn_pre_42m --variante s4_moyen --train "$BN_ALL" --minutes 120 --graine 0 --pas-test
run_train e2_bn_omr_42m --variante s4_moyen --train "$OMR" --init "$OUT/e2_bn_pre_42m/dernier.pt" --minutes 60 --lr 1.5e-4 --graine 0

# 4. Spécialisation ~1 800 BrickHeadz avec validation BrickHeadz dédiée (--val)
log "=== PHASE 4 : SPECIALISATION BRICKHEADZ (~1 800 FIGURINES) ==="
run_train e3_bh_17m --variante s4_base --train "$BH_TRAIN" --val "$BH_VAL" --init "$OUT/e1_bn_omr_g0/modele.pt" --minutes 30 --lr 1e-4 --mesure-tous 500 --graine 0
run_train e3_bh_42m --variante s4_moyen --train "$BH_TRAIN" --val "$BH_VAL" --init "$OUT/e2_bn_omr_42m/modele.pt" --minutes 35 --lr 8e-5 --mesure-tous 500 --graine 0

# 5. Analyse appariée 3 000 questions (identique aux notes 28 et 34)
log "=== PHASE 5 : ANALYSE APPARIEE 3 000 QUESTIONS ==="
PYTHONWARNINGS=ignore "$PY" -u -m brickforge.copilote.analyse \
  --jeu "$JEU" --sortie "$OUT" --n 3000 --module variantes_s5 \
  > logs_s5/analyse.log 2>&1
tail -20 logs_s5/analyse.log >> "$RES"

log "=== FIN SERIE 5 BRICKNET ==="
