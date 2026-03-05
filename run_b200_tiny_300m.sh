#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python tiny/train.py \
  --run="${RUN_NAME:-b200-tiny-300m}" \
  --device-batch-size="${DEVICE_BATCH_SIZE:-64}" \
  --total-batch-size="${TOTAL_BATCH_SIZE:-524288}" \
  --num-epochs="${NUM_EPOCHS:-12}" \
  --n_layer="${N_LAYER:-16}" \
  --n_head="${N_HEAD:-8}" \
  --n_embd="${N_EMBD:-1024}" \
  --weight-decay="${WEIGHT_DECAY:-0.8}" \
  --dropout="${DROPOUT:-0.1}" \
  "$@"
