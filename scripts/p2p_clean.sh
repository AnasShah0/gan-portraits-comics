#!/bin/bash
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans
export OUT_NAME=p2p_clean EPOCHS=60 EXTEND_FROM=30 LR=1e-4 MOUTH_W=20
export NAMES_FILE=data/face2comics/clean.txt INIT_G=models/comic_epoch40.pt INIT_D=runs/p2p/ckpt.pt
exec python -u scripts/p2p_train.py data/p2p_test/test_boy.jpg data/p2p_test/input_user.jpg data/p2p_test/test_face.jpg \
  >> runs/p2p_clean/train.log 2>&1
