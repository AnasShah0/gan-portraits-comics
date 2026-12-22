#!/bin/bash
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans
mkdir -p runs/p2p_aug
cp -n runs/p2p_512/index.html runs/p2p_aug/index.html
export OUT_NAME=p2p_aug RES=512 BATCH=8 EPOCHS=10 LR=1e-4 MOUTH_W=20 VGG_W=10 AUG=1
export NAMES_FILE=data/face2comics/clean.txt INIT_G=models/comic_512_final.pt INIT_D=models/comic_512_final_ckpt.pt
exec python -u scripts/p2p_train.py data/p2p_test512/test_boy.jpg data/p2p_test512/input_user.jpg data/p2p_test512/test_face.jpg >> runs/p2p_aug/train.log 2>&1
