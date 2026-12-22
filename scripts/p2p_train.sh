#!/bin/bash
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans
export EPOCHS=${EPOCHS:-70}
export EXTEND_FROM=${EXTEND_FROM:-40}
exec python -u scripts/p2p_train.py data/p2p_test/test_boy.jpg data/p2p_test/input_user.jpg data/p2p_test/test_face.jpg \
  >> runs/p2p/train.log 2>&1
