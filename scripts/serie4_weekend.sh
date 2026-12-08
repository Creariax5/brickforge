#!/usr/bin/env bash
# ATTENTION : script HISTORIQUE (série 4, week-end du 5-7/12/2026), gardé pour mémoire. Ne pas relancer tel quel :
# il tourne sur la copie du Mac (~/brickforge-copilote, ancienne disposition brickforge/copilote/), avec des
# environnements Python et des données hors dépôt (data/copilote/jeu2, procbrick, …). À adapter avant toute nouvelle série.
#
# File du week-end (Série 4) : données élargies (OMR intra-étapes + sous-modèles + ProcBrick 100k),
# pointeur sur les vrais points de la porteuse, passage à l'échelle (17M / 42M / 92M), spécialisation BrickHeadz,
# puis analyse appariée (3 000 questions) et mesure survie/collisions (à la BrickNet, avec et sans buildcheck).
#
# Budget total estimé : ~49 h sur Mac Studio (M-series MPS), marge de ~14 h avant lundi 8 h.
# Résilient : set +e, idempotent (saute les essais déjà terminés avec resultats.json).

set +e
# Tourne sur la copie du Mac (~/brickforge-copilote), qui garde l'ancienne disposition (brickforge/copilote/).
# Dans ce dépôt, le code est désormais dans projets/copilote/ (paquet « copilote ») : adapter avant une nouvelle série.
cd ~/brickforge-copilote || exit 1

PY=~/hunyuan/env/bin/python
BNPY=~/bnvenv/bin/python
JEU=data/copilote/jeu2
AUG=data/copilote/jeu2_aug
PB=data/copilote/procbrick/train_100k.npy
OUT=data/copilote/serie4
RES=serie4_resultats.txt

mkdir -p "$OUT" logs_s4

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
    > "logs_s4/${nom}.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -f "$OUT/$nom/resultats.json" ]; then
    grep "^RESULTAT " "logs_s4/${nom}.log" | tail -1 >> "$RES"
    log "OK $nom"
  else
    log "ERREUR $nom (code $rc)"
  fi
}

log "=== DEBUT SERIE 4 WEEK-END ==="

# Figer la version du module pour analyse.py (sans écraser si déjà figée)
[ -f brickforge/copilote/variantes_s4.py ] || cp brickforge/copilote/variantes.py brickforge/copilote/variantes_s4.py

# ------------------------------------------------------------------ PHASE 0 : DONNEES (~40 min)
if [ ! -f "$AUG/train_etapes.npy" ] || [ ! -f "$AUG/train_sous.npy" ] || [ ! -f "$AUG/train_bh.npy" ]; then
  log "PHASE 0a : génération OMR augmenté (étapes + sous-modèles + BrickHeadz)"
  PYTHONWARNINGS=ignore "$PY" -u -m brickforge.copilote.augmenter \
    --jeu "$JEU" --sortie "$AUG" --k-perm 4 --k-perm-sous 2 --proc 10 \
    > logs_s4/phase0_aug.log 2>&1
  tail -12 logs_s4/phase0_aug.log >> "$RES"
fi

if [ ! -f "$PB" ]; then
  log "PHASE 0b : conversion ProcBrick 100 000 modèles → $PB"
  PYTHONWARNINGS=ignore "$BNPY" -u -m brickforge.copilote.procbrick_conv \
    --src data/brickflow/train/pt --bn-data data/brickflow_bn \
    --jeu "$JEU" --sortie "$PB" --n 100000 --proc 10 \
    > logs_s4/phase0_pb.log 2>&1
  grep "^CONV " logs_s4/phase0_pb.log | tail -1 >> "$RES"
fi

OMR="$JEU/train.npy"
ETAPES="$AUG/train_etapes.npy"
OMR_AUG="$AUG/train_etapes.npy,$AUG/train_sous.npy"
BH_TRAIN="$AUG/train_bh.npy"

# ------------------------------------------------------------------ PHASE 1 : ABLATIONS DONNEES + POINTEUR POINTS (~13.3 h)
log "=== PHASE 1 : ABLATIONS DONNEES (17M, 2 graines × 40 min) ==="

# 1. Référence OMR seul (r3_32)
run_train d0_omr_g0 --variante s4_base --train "$OMR" --minutes 40 --graine 0
run_train d0_omr_g1 --variante s4_base --train "$OMR" --minutes 40 --graine 1

# 2. OMR mélange intra-étape (ordre officiel des étapes intact, ~4.2×)
run_train d1_etapes_g0 --variante s4_base --train "$ETAPES" --minutes 40 --graine 0
run_train d1_etapes_g1 --variante s4_base --train "$ETAPES" --minutes 40 --graine 1

# 3. OMR mélange intra-étape + sous-modèles autonomes (~6.5×)
run_train d2_aug_g0 --variante s4_base --train "$OMR_AUG" --minutes 40 --graine 0
run_train d2_aug_g1 --variante s4_base --train "$OMR_AUG" --minutes 40 --graine 1

# 4. Pré-entraînement ProcBrick (120 min, perte couleur ignorée) → affinage OMR & OMR augmenté
run_train pb_base_17m --variante s4_base --train "$PB" --minutes 120 --graine 0 --ignorer-couleur --pas-test
run_train d3_pb_omr_g0 --variante s4_base --train "$OMR" --init "$OUT/pb_base_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 0
run_train d3_pb_omr_g1 --variante s4_base --train "$OMR" --init "$OUT/pb_base_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 1
run_train d4_pb_aug_g0 --variante s4_base --train "$OMR_AUG" --init "$OUT/pb_base_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 0
run_train d4_pb_aug_g1 --variante s4_base --train "$OMR_AUG" --init "$OUT/pb_base_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 1

# 5. Pointeur sur les vrais points de la porteuse (s4_pts) : seul et après ProcBrick
run_train d5_pts_aug_g0 --variante s4_pts --train "$OMR_AUG" --minutes 40 --graine 0
run_train d5_pts_aug_g1 --variante s4_pts --train "$OMR_AUG" --minutes 40 --graine 1
run_train pb_pts_17m --variante s4_pts --train "$PB" --minutes 120 --graine 0 --ignorer-couleur --pas-test
run_train d6_pb_pts_aug_g0 --variante s4_pts --train "$OMR_AUG" --init "$OUT/pb_pts_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 0
run_train d6_pb_pts_aug_g1 --variante s4_pts --train "$OMR_AUG" --init "$OUT/pb_pts_17m/modele.pt" --minutes 40 --lr 1.5e-4 --graine 1

# ------------------------------------------------------------------ PHASE 2 : TAILLE DU MODELE APRES PROCBRICK (~23.5 h)
log "=== PHASE 2 : PASSAGE A L'ECHELLE (17M long / 42M / 92M) ==="

# 17M long (témoin à budget long)
run_train pb_base_long --variante s4_base --train "$PB" --minutes 240 --graine 0 --ignorer-couleur --pas-test
run_train d9_base_long_aug --variante s4_base --train "$OMR_AUG" --init "$OUT/pb_base_long/modele.pt" --minutes 120 --lr 1.5e-4 --graine 0

# 42M (s4_moyen) : ProcBrick 4h → OMR augmenté 2 × 90 min + témoin sans ProcBrick
run_train pb_moyen_42m --variante s4_moyen --train "$PB" --minutes 240 --graine 0 --ignorer-couleur --pas-test
run_train d7_moyen_aug_g0 --variante s4_moyen --train "$OMR_AUG" --init "$OUT/pb_moyen_42m/modele.pt" --minutes 90 --lr 1.5e-4 --graine 0
run_train d7_moyen_aug_g1 --variante s4_moyen --train "$OMR_AUG" --init "$OUT/pb_moyen_42m/modele.pt" --minutes 90 --lr 1.5e-4 --graine 1
run_train d7b_moyen_omr_seul --variante s4_moyen --train "$OMR_AUG" --minutes 90 --graine 0

# 92M (s4_gros, lot=128) : ProcBrick 6h → OMR augmenté 3h
run_train pb_gros_90m --variante s4_gros --train "$PB" --minutes 360 --lot 128 --lr 2e-4 --graine 0 --ignorer-couleur --pas-test
run_train d8_gros_aug --variante s4_gros --train "$OMR_AUG" --init "$OUT/pb_gros_90m/modele.pt" --minutes 180 --lot 128 --lr 1e-4 --graine 0

# ------------------------------------------------------------------ PHASE 3 : CHAMPION DIMANCHE + BRICKHEADZ + ANALYSES (~11.5 h)
log "=== PHASE 3 : CHAMPION + BRICKHEADZ + ANALYSES ==="

CHAMP_VAR=$("$PY" - << 'EOF'
import json
from pathlib import Path
def score(noms):
    vals = []
    for n in noms:
        p = Path("data/copilote/serie4") / n / "resultats.json"
        if p.exists():
            d = json.loads(p.read_text())
            vals.append(d.get("test", {}).get("accroche_top5", 0.0))
    return sum(vals) / len(vals) if vals else 0.0
s_base = score(["d4_pb_aug_g0", "d4_pb_aug_g1"])
s_pts = score(["d6_pb_pts_aug_g0", "d6_pb_pts_aug_g1"])
print("s4_moyen_pts" if s_pts > s_base + 0.005 else "s4_moyen")
EOF
)
log "Champion sélectionné pour l'entraînement long (42M) : $CHAMP_VAR"

run_train pb_champion --variante "$CHAMP_VAR" --train "$PB" --minutes 360 --graine 2 --ignorer-couleur --pas-test
run_train d10_champion_aug --variante "$CHAMP_VAR" --train "$OMR_AUG" --init "$OUT/pb_champion/modele.pt" --minutes 240 --lr 1.5e-4 --graine 2
run_train d11_champion_bh --variante "$CHAMP_VAR" --train "$BH_TRAIN" --init "$OUT/d10_champion_aug/modele.pt" --minutes 20 --lr 5e-5 --mesure-tous 500 --graine 2

# Analyse appariée (3 000 questions du test) sur tous les modèles de la série 4
log "ANALYSE 3 000 questions sur tous les modèles de $OUT"
PYTHONWARNINGS=ignore "$PY" -u -m brickforge.copilote.analyse \
  --jeu "$JEU" --sortie "$OUT" --n 3000 --module variantes_s4 \
  > logs_s4/analyse.log 2>&1
tail -25 logs_s4/analyse.log >> "$RES"

# Mesure survie/collisions (à la BrickNet, avec et sans buildcheck) sur les modèles clés
log "SURVIE (n=30, 100 pièces) sur les modèles clés"
for m in d0_omr_g0 d2_aug_g0 d4_pb_aug_g0 d6_pb_pts_aug_g0 d7_moyen_aug_g0 d8_gros_aug d10_champion_aug; do
  if [ -f "$OUT/$m/modele.pt" ] && [ ! -f "$OUT/$m/survie.json" ]; then
    log "SURVIE $m"
    PYTHONWARNINGS=ignore "$PY" -u -m brickforge.copilote.survie \
      --modele "$OUT/$m/modele.pt" --jeu "$JEU" --n 30 --pieces 100 \
      --sortie "$OUT/$m/survie.json" --ldr "$OUT/$m/survie_ldr" \
      > "logs_s4/survie_${m}.log" 2>&1
    grep "^SURVIE " "logs_s4/survie_${m}.log" | tail -1 >> "$RES"
  fi
done

log "=== FIN SERIE 4 WEEK-END ==="
