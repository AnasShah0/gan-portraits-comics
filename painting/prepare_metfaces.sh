#!/usr/bin/env bash
# Convert MetFaces (1024 px, already aligned) into a 256x256 StyleGAN dataset zip.
# Needs the official NVlabs/stylegan3 repo: STYLEGAN3_DIR=/path/to/stylegan3
# Download metfaces.zip from https://github.com/NVlabs/metfaces-dataset into data/raw/ first.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"
cd "${STYLEGAN3_DIR:?set STYLEGAN3_DIR to your NVlabs/stylegan3 checkout}"
python dataset_tool.py --source="$ROOT/data/raw/metfaces.zip" --dest="$ROOT/data/metfaces-256x256.zip" --resolution=256x256
