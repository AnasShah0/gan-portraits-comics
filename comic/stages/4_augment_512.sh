#!/usr/bin/env bash
# Stage 4: 10 more epochs with lighting/colour/geometry augmentation on the photo. Final model: runs/comic_512_aug/G_latest.pt
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"; cd "$ROOT"
export OUT_NAME=comic_512_aug RES=512 BATCH=8 EPOCHS=10 LR=1e-4 MOUTH_W=20 VGG_W=10 AUG=1
export NAMES_FILE=data/face2comics/clean.txt
export INIT_G=runs/comic_512/G_latest.pt INIT_D=runs/comic_512/ckpt.pt
mkdir -p "runs/$OUT_NAME"
python -u "$REPO/comic/train.py" 2>&1 | tee -a "runs/$OUT_NAME/train.log"
