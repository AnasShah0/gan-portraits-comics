#!/bin/bash
set -e
source ~/venvs/sg3/bin/activate
cd /mnt/d/gans/data/face2comics
for p in faces comics; do
  [ -f $p.done ] && continue
  wget -q -c https://github.com/Sxela/face2comics/releases/download/v2.0.0/face2comics_v2.0.0_by_Sxela_$p.tar -O $p.tar
  tar xf $p.tar && touch $p.done && echo "extracted $p"
done
find . -maxdepth 3 -type d | head
python - <<'PY'
import os, glob
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
root='/mnt/d/gans/data/face2comics'
A=sorted(glob.glob(f'{root}/**/faces/*.jpg',recursive=True)) or sorted(glob.glob(f'{root}/**/face*/**/*.jpg',recursive=True))
B=sorted(glob.glob(f'{root}/**/comics/*.jpg',recursive=True)) or sorted(glob.glob(f'{root}/**/comic*/**/*.jpg',recursive=True))
print('found', len(A), len(B), A[:1], B[:1])
os.makedirs(f'{root}/256/A',exist_ok=True); os.makedirs(f'{root}/256/B',exist_ok=True)
def job(args):
    src,dst=args
    if not os.path.exists(dst): Image.open(src).convert('RGB').resize((256,256),Image.Resampling.LANCZOS).save(dst,quality=95)
jobs=[(p,f'{root}/256/A/{os.path.basename(p)}') for p in A]+[(p,f'{root}/256/B/{os.path.basename(p)}') for p in B]
with ProcessPoolExecutor(8) as ex: list(ex.map(job,jobs,chunksize=64))
print('resized', len(os.listdir(f'{root}/256/A')), len(os.listdir(f'{root}/256/B')))
PY
echo PREP_DONE
