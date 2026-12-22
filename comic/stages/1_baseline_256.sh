#!/usr/bin/env bash
# Stage 1: baseline pix2pix at 256 px on all 10,000 pairs.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"; cd "$ROOT"
export OUT_NAME=comic_256_baseline RES=256 EPOCHS=40
mkdir -p "runs/$OUT_NAME"
python -u "$REPO/comic/train.py" 2>&1 | tee -a "runs/$OUT_NAME/train.log"
