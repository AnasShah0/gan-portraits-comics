#!/bin/bash
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans && python scripts/filter_pairs.py 2>&1 | grep -v Warning
