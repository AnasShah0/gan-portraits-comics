#!/usr/bin/env bash
# Start the GAN painter web app. Usage: bash gen_app.sh [model.pkl] [port]
source ~/venvs/sg3/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
cd /mnt/d/gans/stylegan3
exec python ../scripts/gen_app.py "${1:-/mnt/d/gans/models/painting_epoch196.pkl}" "${2:-8001}"
