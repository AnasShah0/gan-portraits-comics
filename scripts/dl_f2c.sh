#!/bin/bash
cd /mnt/d/gans/data/face2comics
for p in faces comics; do
  wget -q -c https://github.com/Sxela/face2comics/releases/download/v2.0.0/face2comics_v2.0.0_by_Sxela_$p.tar -O $p.tar && tar xf $p.tar && echo "done $p"
done
ls | head; du -sh .
