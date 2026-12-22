"""Resize the 1024px face2comics pairs into data/face2comics/<SIZE>/{A,B} (A = photo, B = comic).
Usage: python comic/prepare_data.py 256   (and again with 512)"""
import os, sys, glob
from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FACE2COMICS

S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
root = str(FACE2COMICS)


def job(a):
    src, dst = a
    if not os.path.exists(dst):
        Image.open(src).convert('RGB').resize((S, S), Image.Resampling.LANCZOS).save(dst, quality=95)


if __name__ == '__main__':
    jobs = []
    for sub, k in (('faces', 'A'), ('comics', 'B')):
        os.makedirs(f'{root}/{S}/{k}', exist_ok=True)
        jobs += [(p, f'{root}/{S}/{k}/{os.path.basename(p)}') for p in glob.glob(f'{root}/**/{sub}/*.jpg', recursive=True)]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(job, jobs, chunksize=64))
    print('resized', len(os.listdir(f'{root}/{S}/A')), len(os.listdir(f'{root}/{S}/B')), flush=True)
