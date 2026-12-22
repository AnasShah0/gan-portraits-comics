#!/usr/bin/env bash
# Fine-tune FFHQ-256 (paper256 architecture) -> MetFaces 256 on one RTX 3090.
# Usage: bash train.sh [kimg] [resume_pkl]
#   Resume an interrupted run: bash train.sh <kimg_left> /mnt/d/gans/runs/<run>/network-snapshot-XXXXXX.pkl
set -euo pipefail
source ~/venvs/sg3/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
KIMG=${1:-600}
RESUME=${2:-/mnt/d/gans/weights/ffhq-res256-mirror-paper256-noaug.pkl}
cd /mnt/d/gans/stylegan3
python train.py \
  --outdir=/mnt/d/gans/runs --desc=metfaces256-ft \
  --cfg=stylegan2 --data=/mnt/d/gans/data/metfaces-256x256.zip \
  --gpus=1 --batch=32 --batch-gpu=32 \
  --gamma=1 --mirror=1 --aug=ada --target=0.6 \
  --cbase=16384 --map-depth=8 --mbstd-group=8 \
  --glr=0.0025 --dlr=0.0025 --freezed=4 \
  --kimg="$KIMG" --tick=2 --snap=10 --metrics=none \
  --resume="$RESUME"
