#!/usr/bin/env bash
# Lance Phase 5 RL CUDA (100 % Gemma 4 31B Direct ORPO) sur RunPod A100 80 Go.
# Protège le disque système '/' (55 Go libres) en plaçant HF_HOME sur /workspace (99 Go libres)
# tout en réutilisant Qwen3.5-9B déjà téléchargé via symlink (0 Go dupliqué).
set -euo pipefail

export HF_HOME=/workspace/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export BRICKNET_DATA="${BRICKNET_DATA:-/workspace/bricknet_data}"
export PYTHONPATH="/workspace/brickforge_src:${PYTHONPATH:-}"

mkdir -p "$HF_HOME/hub"

# Réutilise le cache Qwen3.5-9B déjà présent sur /root/.cache sans re-télécharger 19 Go
QWEN_SRC="/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B"
QWEN_DST="$HF_HOME/hub/models--Qwen--Qwen3.5-9B"
if [ -d "$QWEN_SRC" ] && [ ! -e "$QWEN_DST" ]; then
  ln -s "$QWEN_SRC" "$QWEN_DST"
fi

INIT_ADAPTER="${1:-/workspace/runs/p4_stage2_bf16/checkpoints/best_val}"
RL_DIR="${2:-/workspace/runs/p5_rl_gemma_a100}"
PROMPTS="${3:-/workspace/rl_prompts.jsonl}"
EXTRA_ARGS=("${@:4}")

for p in "$INIT_ADAPTER/adapter_config.json" "$PROMPTS" "$BRICKNET_DATA"; do
  if [ ! -e "$p" ]; then
    echo "❌ Prérequis manquant : $p" >&2
    exit 1
  fi
done

echo "=== [$(date -Is)] START PHASE 5 RL GEMMA-4-31B DIRECT ORPO ==="
echo "  HF_HOME=$HF_HOME | BRICKNET_DATA=$BRICKNET_DATA"
echo "  INIT_ADAPTER=$INIT_ADAPTER"
echo "  RL_DIR=$RL_DIR | PROMPTS=$PROMPTS"

python3 -u -m projets.train_vlm.rl_gemma_direct_cuda \
  --rl-dir "$RL_DIR" \
  --init-adapter "$INIT_ADAPTER" \
  --prompts "$PROMPTS" \
  --rounds 15 \
  --prompts-per-round 48 \
  --n-candidates 4 \
  "${EXTRA_ARGS[@]}"
