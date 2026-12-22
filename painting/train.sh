#!/usr/bin/env bash
# Fine-tune NVIDIA's FFHQ-256 StyleGAN2 (paper256 config) on MetFaces 256 with ADA.
# Usage: bash painting/train.sh [kimg] [resume_pkl]
#   Resume an interrupted run: bash painting/train.sh <kimg_left> runs/<run>/network-snapshot-XXXXXX.pkl
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"
KIMG=${1:-600}
RESUME=$(realpath "${2:-$ROOT/weights/ffhq-res256-mirror-paper256-noaug.pkl}")
cd "${STYLEGAN3_DIR:?set STYLEGAN3_DIR to your NVlabs/stylegan3 checkout}"
python train.py \
  --outdir="$ROOT/runs" --desc=metfaces256-ft \
  --cfg=stylegan2 --data="$ROOT/data/metfaces-256x256.zip" \
  --gpus=1 --batch=32 --batch-gpu=32 \
  --gamma=1 --mirror=1 --aug=ada --target=0.6 \
  --cbase=16384 --map-depth=8 --mbstd-group=8 \
  --glr=0.0025 --dlr=0.0025 --freezed=4 \
  --kimg="$KIMG" --tick=2 --snap=10 --metrics=none \
  --resume="$RESUME"
