#!/usr/bin/env bash
# Convert MetFaces (1024px, already aligned) into a 256x256 StyleGAN dataset zip.
set -euo pipefail
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans/stylegan3
python dataset_tool.py \
  --source=/mnt/d/gans/data/raw/metfaces.zip \
  --dest=/mnt/d/gans/data/metfaces-256x256.zip \
  --resolution=256x256
