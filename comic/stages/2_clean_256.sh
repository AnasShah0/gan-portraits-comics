#!/usr/bin/env bash
# Stage 2: continue on the 6,000 clean pairs (comic/filter_pairs.py) with the smile-preserving loss.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"; cd "$ROOT"
export OUT_NAME=comic_256_clean RES=256 EPOCHS=30 LR=1e-4 MOUTH_W=20
export NAMES_FILE=data/face2comics/clean.txt
export INIT_G=runs/comic_256_baseline/G_latest.pt INIT_D=runs/comic_256_baseline/ckpt.pt
mkdir -p "runs/$OUT_NAME"
python -u "$REPO/comic/train.py" 2>&1 | tee -a "runs/$OUT_NAME/train.log"
