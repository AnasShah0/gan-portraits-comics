"""Turn a face photo into a comic with a trained generator.

Usage: python comic/infer.py photo.jpg --model models/comic_512.pt [--out result.jpg] [--res 512]
Writes <out> (aligned photo | comic, side by side) and <out>_comic.jpg (comic only).
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comic.models import UNet
from comic.align_faces import align


def load_generator(path, device='cuda'):
    G = UNet().to(device).eval()
    G.load_state_dict(torch.load(path, map_location=device))
    return G


@torch.no_grad()
def to_comic(G, face, res=512):
    """face: aligned PIL image -> comic PIL image (res x res)."""
    dev = next(G.parameters()).device
    x = torch.from_numpy(np.asarray(face.resize((res, res), Image.Resampling.LANCZOS)).copy())
    x = x.permute(2, 0, 1).float()[None].to(dev) / 127.5 - 1
    y = G(x)[0]
    return Image.fromarray(((y.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('photo'); ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='comic.jpg'); ap.add_argument('--res', type=int, default=512)
    a = ap.parse_args()
    face = align(Image.open(a.photo), a.res)
    comic = to_comic(load_generator(a.model), face, a.res)
    side = Image.new('RGB', (2 * a.res, a.res)); side.paste(face, (0, 0)); side.paste(comic, (a.res, 0))
    side.save(a.out, quality=93)
    comic.save(str(Path(a.out).with_suffix('')) + '_comic.jpg', quality=95)
    print('saved', a.out)
