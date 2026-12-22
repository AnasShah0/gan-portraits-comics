"""Local web app for both models.

  Generate        : StyleGAN2 painted portrait from random noise, replayed stage by stage (4x4 -> 256x256).
  Comic my photo  : upload a face photo -> align to 512 -> pix2pix generator -> comic.

Usage: STYLEGAN3_DIR=/path/to/stylegan3 python app/server.py --painting models/painting.pkl --comic models/comic_512.pt
Then open http://localhost:8001
"""
import argparse, base64, io, json, os, random, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np, torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, os.environ.get('STYLEGAN3_DIR', ''))  # dnnlib + legacy from NVlabs/stylegan3, to load the .pkl
import dnnlib, legacy
from comic.align_faces import align
from comic.infer import load_generator, to_comic

ap = argparse.ArgumentParser()
ap.add_argument('--painting', required=True, help='StyleGAN2 .pkl fine-tuned on MetFaces')
ap.add_argument('--comic', required=True, help='pix2pix generator .pt')
ap.add_argument('--port', type=int, default=8001)
args = ap.parse_args()

dev = torch.device('cuda')
LOCK = threading.Lock()
with dnnlib.util.open_url(args.painting) as f:
    GP = legacy.load_network_pkl(f)['G_ema'].to(dev).eval().requires_grad_(False)
GC = load_generator(args.comic)
RES = GP.synthesis.block_resolutions
print('models loaded', flush=True)


def png64(a, fmt='PNG'):
    if isinstance(a, torch.Tensor):
        a = (a.permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
    if not isinstance(a, Image.Image):
        a = Image.fromarray(a)
    b = io.BytesIO(); a.save(b, fmt, quality=90)
    return f'data:image/{fmt.lower()};base64,' + base64.b64encode(b.getvalue()).decode()


@torch.no_grad()
def generate(seed):
    """Painted portrait from noise; returns every synthesis stage so the page can replay them."""
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, GP.z_dim)).float().to(dev)
    out = [{'name': 'INPUT // 512 random numbers', 'png': png64(((z[0].reshape(16, 32).cpu().numpy() * 50) + 128).clip(0, 255).astype(np.uint8))}]
    ws = GP.mapping(z, None, truncation_psi=0.7)
    out.append({'name': 'MAPPING NETWORK // noise -> style code (8 layers)',
                'png': png64(((ws[0, 0].reshape(16, 32).cpu().numpy() * 40) + 128).clip(0, 255).astype(np.uint8))})
    x = img = None; i = 0
    for k, res in enumerate(RES):
        blk = getattr(GP.synthesis, f'b{res}')
        x, img = blk(x, img, ws.narrow(1, i, blk.num_conv + blk.num_torgb), noise_mode='const')
        i += blk.num_conv
        t = img[0] if res == RES[-1] else (img[0] - img[0].mean()) / (img[0].std() + 1e-8) * 0.5
        out.append({'name': f'SYNTHESIS LAYER {k + 1}/{len(RES)} // {res}x{res}', 'png': png64(t)})
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def _send(self, body, ctype):
        self.send_response(200); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == '/gen':
            seed = int(parse_qs(u.query).get('seed', [random.randint(0, 99999)])[0])
            with LOCK:
                self._send(json.dumps(generate(seed)).encode(), 'application/json')
        else:
            self._send((HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')

    def do_POST(self):  # body = raw image bytes; response = NDJSON stream of events
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.end_headers()

        def emit(ev):
            self.wfile.write((json.dumps(ev) + '\n').encode()); self.wfile.flush()
        try:
            pil = Image.open(io.BytesIO(data)).convert('RGB')
            emit({'type': 'log', 'msg': f'image received {pil.width}x{pil.height}'})
            face = align(pil, 512)
            emit({'type': 'aligned', 'img': png64(face, 'JPEG'), 'msg': 'face detected + aligned to 512x512'})
            with LOCK:
                t0 = time.time(); comic = to_comic(GC, face, 512); torch.cuda.synchronize()
            emit({'type': 'done', 'comic': png64(comic, 'JPEG'), 'ms': round((time.time() - t0) * 1000)})
        except Exception as e:
            traceback.print_exc()
            emit({'type': 'error', 'msg': str(e)})

    def log_message(self, *a):
        pass


print(f'open http://localhost:{args.port}', flush=True)
ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()
