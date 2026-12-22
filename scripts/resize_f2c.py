"""Resize face2comics 1024px pairs to SIZE (argv[1]) into data/face2comics/<SIZE>/{A,B}."""
import os, sys, glob
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

S = int(sys.argv[1])
root = '/mnt/d/gans/data/face2comics'


def job(a):
    src, dst = a
    if not os.path.exists(dst):
        Image.open(src).convert('RGB').resize((S, S), Image.Resampling.LANCZOS).save(dst, quality=95)


if __name__ == '__main__':
    jobs = []
    for sub, k in (('faces', 'A'), ('comics', 'B')):
        os.makedirs(f'{root}/{S}/{k}', exist_ok=True)
        jobs += [(p, f'{root}/{S}/{k}/{os.path.basename(p)}') for p in glob.glob(f'{root}/{sub}/*.jpg')]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(job, jobs, chunksize=64))
    print('resized', len(os.listdir(f'{root}/{S}/A')), len(os.listdir(f'{root}/{S}/B')), flush=True)
