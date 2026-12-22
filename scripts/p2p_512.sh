#!/bin/bash
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans
export OUT_NAME=p2p_512 RES=512 BATCH=8 EPOCHS=${EPOCHS:-24} EXTEND_FROM=12 LR=1e-4 MOUTH_W=20 VGG_W=10
export NAMES_FILE=data/face2comics/clean.txt INIT_G=models/comic_clean_256.pt INIT_D=models/comic_clean_256_ckpt.pt
exec python -u scripts/p2p_train.py data/p2p_test512/test_boy.jpg data/p2p_test512/input_user.jpg data/p2p_test512/test_face.jpg \
  >> runs/p2p_512/train.log 2>&1
