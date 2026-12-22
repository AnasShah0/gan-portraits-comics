"""Keep only face2comics pairs whose comic keeps the photo's expression (mouth shape).
68-pt LBF landmarks on photo (A) and comic (B); compare mouth width, opening and corner lift
(normalised by eye distance). Writes data/face2comics/clean.txt + a preview of dropped/kept pairs."""
import os, sys, glob, numpy as np, cv2
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FACE2COMICS, RUNS, YUNET, LBF

R = f'{FACE2COMICS}/256'
_det = _lbf = None


def feats(path):
    global _det, _lbf
    if _det is None:
        _det = cv2.FaceDetectorYN.create(str(YUNET), '', (256, 256), 0.5, 0.3, 50)
        _lbf = cv2.face.createFacemarkLBF(); _lbf.loadModel(str(LBF))
    im = cv2.imread(path)
    _, f = _det.detect(im)
    box = np.array([[f[0][:4]]], np.int32)[0] if f is not None and len(f) else np.array([[48, 48, 160, 160]], np.int32)
    ok, lm = _lbf.fit(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), box)
    p = lm[0][0]
    iod = np.linalg.norm(p[36:42].mean(0) - p[42:48].mean(0)) + 1e-6
    width = np.linalg.norm(p[54] - p[48]) / iod
    opening = np.linalg.norm(p[66] - p[62]) / iod
    lift = ((p[62, 1] + p[66, 1]) / 2 - (p[48, 1] + p[54, 1]) / 2) / iod  # >0: corners above centre = smile
    return width, opening, lift


def pair(n):
    try:
        return n, feats(f'{R}/A/{n}'), feats(f'{R}/B/{n}')
    except Exception:
        return n, None, None


if __name__ == '__main__':
    names = sorted(os.path.basename(p) for p in glob.glob(f'{R}/A/*.jpg'))
    with ProcessPoolExecutor(8) as ex:
        res = [r for r in ex.map(pair, names, chunksize=64) if r[1] is not None]
    N = [r[0] for r in res]; A = np.array([r[1] for r in res]); B = np.array([r[2] for r in res])
    d = np.abs(A - B)
    print('pairs measured', len(N))
    for k, nm in enumerate(['width', 'opening', 'lift']):
        print(f'{nm}: photo {A[:, k].mean():.3f}  comic {B[:, k].mean():.3f}  |diff| median {np.median(d[:, k]):.3f} p90 {np.percentile(d[:, k], 90):.3f}')
    # score = each diff relative to its own median; keep pairs where no part of the mouth changed much
    z = d / np.median(d, 0)
    score = z.max(1)
    keep = score < np.percentile(score, 60)
    print('kept', keep.sum(), 'dropped', (~keep).sum())
    open(f'{FACE2COMICS}/clean.txt', 'w').write('\n'.join(n for n, k in zip(N, keep) if k))
    # preview: top row = most changed (dropped), bottom = kept
    order = np.argsort(-score)
    drop8 = [N[i] for i in order[:8]]; keep8 = [N[i] for i in order[-8:]]
    rows = []
    for grp in (drop8, keep8):
        rows.append(np.concatenate([np.asarray(Image.open(f'{R}/A/{n}')) for n in grp], 1))
        rows.append(np.concatenate([np.asarray(Image.open(f'{R}/B/{n}')) for n in grp], 1))
    os.makedirs(RUNS, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(f'{RUNS}/filter_preview.jpg', quality=88)
    print('FILTER_DONE')
