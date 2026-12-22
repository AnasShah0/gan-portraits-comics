"""FFHQ-style face alignment from the 5 YuNet landmarks (eyes, nose, mouth corners).
Usage: SIZE=512 python comic/align_faces.py out_dir img1.jpg img2.jpg ..."""
import os, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import YUNET

DET = cv2.FaceDetectorYN.create(str(YUNET), '', (320, 320), 0.6, 0.3, 5000)


def align(pil, size=256):
    im = np.asarray(pil.convert('RGB'))
    h, w = im.shape[:2]
    s = 1024 / max(h, w)
    small = cv2.resize(im, (int(w * s), int(h * s))) if s < 1 else im
    DET.setInputSize((small.shape[1], small.shape[0]))
    _, faces = DET.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        raise ValueError('No face found in the image')
    f = max(faces, key=lambda r: r[2] * r[3]) / (s if s < 1 else 1)
    lm = f[4:14].reshape(5, 2)
    eyes = lm[[0, 1]][np.argsort(lm[[0, 1], 0])]; mouth = lm[[3, 4]][np.argsort(lm[[3, 4], 0])]
    eye_avg = eyes.mean(0); eye_to_eye = eyes[1] - eyes[0]
    mouth_avg = mouth.mean(0); eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x); x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    pad = int(np.hypot(*x) * 1.5)
    # pad with blurred edge colour so tight crops still fill the FFHQ frame
    padded = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode='edge').astype(np.float32)
    blur = cv2.GaussianBlur(padded, (0, 0), max(4, pad / 4))
    valid = np.zeros(padded.shape[:2], np.float32); valid[pad:pad + h, pad:pad + w] = 1
    padded = padded * valid[..., None] + blur * (1 - valid[..., None])
    q = (quad + pad + 0.5).flatten()
    out = Image.fromarray(padded.clip(0, 255).astype(np.uint8)).transform((1024, 1024), Image.Transform.QUAD, q, Image.Resampling.BILINEAR)
    return out.resize((size, size), Image.Resampling.LANCZOS)


if __name__ == '__main__':
    od = sys.argv[1]; os.makedirs(od, exist_ok=True)
    for p in sys.argv[2:]:
        try:
            align(Image.open(p), int(os.environ.get('SIZE', 256))).save(f'{od}/{os.path.splitext(os.path.basename(p))[0]}.jpg', quality=95)
            print('ok', p)
        except Exception as e:
            print('fail', p, e)
