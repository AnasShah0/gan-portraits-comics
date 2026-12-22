#!/usr/bin/env bash
# Stage 3: fine-tune at 512 px and add a VGG perceptual loss. We stopped it after epoch 20 (loss had flattened).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"; cd "$ROOT"
export OUT_NAME=comic_512 RES=512 BATCH=8 EPOCHS=24 EXTEND_FROM=12 LR=1e-4 MOUTH_W=20 VGG_W=10
export NAMES_FILE=data/face2comics/clean.txt
export INIT_G=runs/comic_256_clean/G_latest.pt INIT_D=runs/comic_256_clean/ckpt.pt
mkdir -p "runs/$OUT_NAME"
python -u "$REPO/comic/train.py" 2>&1 | tee -a "runs/$OUT_NAME/train.log"
