"""NEURAL PAINTER - local web app on top of my fine-tuned StyleGAN2.
  Tab 1  GENERATE : random noise -> watch the generator build a face layer by layer (4x4 -> 256x256).
  Tab 2  COMIC ME : upload any face photo -> align (512) -> my pix2pix model (trained on face2comics) -> comic.
Run (cwd = stylegan3): python ../scripts/gen_app.py <painting.pkl> [port]
"""
import base64, io, json, math, random, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np, torch, torch.nn.functional as F, cv2
from PIL import Image
sys.path.insert(0, '.')
import dnnlib, legacy

PAINT_PKL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8001
BASE_PKL = '/mnt/d/gans/weights/ffhq-res256-mirror-paper256-noaug.pkl'
VGG_PT = '/mnt/d/gans/weights/vgg16.pt'
YUNET = '/mnt/d/gans/weights/face_detection_yunet_2023mar.onnx'
dev = torch.device('cuda')
LOCK = threading.Lock()


def load(p):
    with dnnlib.util.open_url(p) as f:
        return legacy.load_network_pkl(f)['G_ema'].to(dev).eval().requires_grad_(False)


GP, G0 = load(PAINT_PKL), load(BASE_PKL)
VGG = torch.jit.load(VGG_PT).eval().to(dev)
with torch.no_grad():
    zs = torch.randn(10000, G0.z_dim, device=dev)
    wsamp = G0.mapping(zs, None)[:, :1, :]
    W_AVG, W_STD = wsamp.mean(0, keepdim=True), (wsamp - wsamp.mean(0, keepdim=True)).square().sum().div(10000).sqrt()
RES = G0.synthesis.block_resolutions
print('models loaded', flush=True)


# ---------------------------------------------------------------- helpers
def png64(a, fmt='PNG'):
    if isinstance(a, torch.Tensor):
        a = (a.permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
    b = io.BytesIO(); Image.fromarray(a).save(b, fmt, quality=90); return f'data:image/{fmt.lower()};base64,' + base64.b64encode(b.getvalue()).decode()


def synth(ws, swap_upto=0, stages=False):
    """Run synthesis block by block. Blocks with res <= swap_upto come from the FFHQ model (structure),
    the rest from the painting model (style). Optionally return every intermediate RGB."""
    x = img = None; i = 0; outs = []
    for res in RES:
        blk = getattr((G0 if res <= swap_upto else GP).synthesis, f'b{res}')
        x, img = blk(x, img, ws.narrow(1, i, blk.num_conv + blk.num_torgb), noise_mode='const')
        i += blk.num_conv
        if stages:
            t = img[0]
            if res < RES[-1]:
                t = (t - t.mean()) / (t.std() + 1e-8) * 0.5
            outs.append((res, t))
    return outs if stages else img


# ---------------------------------------------------------------- tab 1: generate from noise
@torch.no_grad()
def generate(seed):
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, GP.z_dim)).float().to(dev)
    noise = ((z[0].reshape(16, 32).cpu().numpy() * 50) + 128).clip(0, 255).astype(np.uint8)
    out = [{'name': 'INPUT // 512 random numbers (latent z)', 'png': png64(noise)}]
    ws = GP.mapping(z, None, truncation_psi=0.7)
    out.append({'name': 'MAPPING NETWORK // z -> style code w (8 layers)', 'png': png64(((ws[0, 0].reshape(16, 32).cpu().numpy() * 40) + 128).clip(0, 255).astype(np.uint8))})
    for k, (res, t) in enumerate(synth(ws, stages=True)):
        out.append({'name': f'SYNTHESIS LAYER {k + 1}/{len(RES)} // {res}x{res}', 'png': png64(t)})
    return out


# ---------------------------------------------------------------- tab 2: paint my photo
DET = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.6, 0.3, 5000)


def align(pil):
    """FFHQ-style alignment from 5 YuNet landmarks -> 256x256 face crop."""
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
    # Photos are often cropped tighter than FFHQ. Pad with blurred edge colour (not a mirror, which creates
    # fake 'horns'), and return a mask of which pixels are real so the latent search ignores the padding.
    pad = int(np.hypot(*x) * 1.5)
    padded = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode='edge').astype(np.float32)
    blur = cv2.GaussianBlur(padded, (0, 0), max(4, pad / 4))
    valid = np.zeros(padded.shape[:2], np.float32); valid[pad:pad + h, pad:pad + w] = 1
    padded = padded * valid[..., None] + blur * (1 - valid[..., None])
    q = (quad + pad + 0.5).flatten()
    out = Image.fromarray(padded.clip(0, 255).astype(np.uint8)).transform((1024, 1024), Image.Transform.QUAD, q, Image.Resampling.BILINEAR)
    m = Image.fromarray((valid * 255).astype(np.uint8)).transform((1024, 1024), Image.Transform.QUAD, q, Image.Resampling.BILINEAR)
    m = np.asarray(m.resize((256, 256), Image.Resampling.BILINEAR)).astype(np.float32) / 255
    m = cv2.erode((m > 0.5).astype(np.float32), np.ones((5, 5), np.uint8))  # stay clear of the seam
    m = cv2.GaussianBlur(m, (0, 0), 2)
    global LAST_HIRES, LAST_MASK
    LAST_HIRES = np.asarray(out.resize((512, 512), Image.Resampling.LANCZOS))
    LAST_MASK = cv2.GaussianBlur(cv2.resize(m.copy(), (512, 512)), (0, 0), 6)
    return out.resize((256, 256), Image.Resampling.LANCZOS), m


def paint_filter(photo_rgb, ref_rgb):
    """Post-processing (disclosed in the post caption): OpenCV stylization of the aligned photo,
    with the colour palette transferred from the GAN painting."""
    bgr = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    smooth = cv2.edgePreservingFilter(bgr, flags=1, sigma_s=40, sigma_r=0.35)
    st = cv2.xphoto.oilPainting(smooth, 4, 1)  # brush size 4, dynamic ratio 1
    st = cv2.addWeighted(st, 0.85, smooth, 0.15, 0)
    ref = cv2.cvtColor(cv2.resize(ref_rgb, st.shape[1::-1]), cv2.COLOR_RGB2BGR)
    a, b = cv2.cvtColor(st, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c, k in ((0, 0.5), (1, 1.0), (2, 1.0)):  # keep some of the photo's lighting, take the painting's colours
        tgt = (a[..., c] - a[..., c].mean()) / (a[..., c].std() + 1e-6) * b[..., c].std() + b[..., c].mean()
        a[..., c] = a[..., c] * (1 - k) + tgt * k
    out = cv2.cvtColor(a.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    canvas = cv2.GaussianBlur(np.random.RandomState(0).randn(*out.shape[:2]).astype(np.float32), (0, 0), 1.2) * 6
    out = (out.astype(np.float32) + canvas[..., None]).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


LAST_HIRES = None


def project(target_pil, mask, emit, steps=350):
    t = torch.from_numpy(np.asarray(target_pil)).permute(2, 0, 1).float().to(dev)[None]  # 0..255
    tnorm = t / 127.5 - 1
    m = torch.from_numpy(mask).to(dev)[None, None]  # 1 = real photo pixel, 0 = padding (free for the GAN)
    tfeat = VGG(t.clone(), resize_images=False, return_lpips=True)
    w_opt = W_AVG.repeat(1, G0.num_ws, 1).clone().requires_grad_(True)
    opt = torch.optim.Adam([w_opt], lr=0.1, betas=(0.9, 0.999))
    for step in range(steps):
        r = step / steps
        noise_scale = W_STD * 0.05 * max(0.0, 1.0 - r / 0.75) ** 2
        lr = 0.1 * min(1.0, r / 0.05) * (0.5 - 0.5 * math.cos(min(1.0, (1.0 - r) / 0.25) * math.pi))
        for g in opt.param_groups: g['lr'] = lr
        ws = w_opt + torch.randn_like(w_opt) * noise_scale
        img = G0.synthesis(ws, noise_mode='const')
        comp = img * m + tnorm * (1 - m)  # padding area copied from target -> no gradient there
        dist = (tfeat - VGG((comp + 1) * 127.5, resize_images=False, return_lpips=True)).square().sum()
        loss = dist + 2.0 * ((img - tnorm).square() * m).mean() + 0.05 * (w_opt - w_opt.mean(1, keepdim=True)).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 10 == 0 or step == steps - 1:
            with torch.no_grad():
                emit({'type': 'step', 'step': step + 1, 'steps': steps, 'loss': round(float(dist), 4),
                      'recon': png64(img[0], 'JPEG'), 'paint': png64(synth(w_opt, swap_upto=16)[0], 'JPEG')})
    return w_opt.detach()


# ---------------------------------------------------------------- tab 2: comic my photo (pix2pix UNet)
sys.path.insert(0, '/mnt/d/gans/scripts')
from align_faces import align as align512
COMIC_PT = '/mnt/d/gans/models/comic_512_aug.pt'
_src = open('/mnt/d/gans/scripts/infer_comic.py', encoding='utf-8').read()
_ns = {'nn': torch.nn, 'torch': torch}
exec(_src[_src.index('def down('):_src.index('def run(')], _ns)
GC = _ns['UNet']().to(dev).eval()
GC.load_state_dict(torch.load(COMIC_PT, map_location=dev))
print('comic model loaded', flush=True)


def heat(t):  # feature map -> coloured picture (mean activation per pixel)
    m = t.float().abs().mean(1)[0]; m = (m - m.min()) / (m.max() - m.min() + 1e-6)
    m = F.interpolate(m[None, None], size=128, mode='nearest')[0, 0].cpu().numpy()
    return cv2.cvtColor(cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


@torch.no_grad()
def comic(face):
    x = torch.from_numpy(np.asarray(face).copy()).permute(2, 0, 1).float()[None].to(dev) / 127.5 - 1
    stages, sk, h = [], [], x
    for i, m in enumerate(GC.d):
        h = m(h); sk.append(h)
        if i in (1, 3, 5, 7): stages.append({'name': f'encoder {h.shape[-1]}x{h.shape[-1]}', 'png': png64(heat(h), 'JPEG')})
    sk = sk[:-1][::-1]
    for i, (m, k) in enumerate(zip(GC.u, sk)):
        h = torch.cat([m(h), k], 1)
        if i in (1, 3, 5, 6): stages.append({'name': f'decoder {h.shape[-1]}x{h.shape[-1]}', 'png': png64(heat(h), 'JPEG')})
    y = GC.out(h)[0]
    return ((y.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy(), stages


# ---------------------------------------------------------------- web
def PAGE():
    with open('/mnt/d/gans/scripts/gen_app.html', encoding='utf-8') as fh:
        return fh.read()


class H(BaseHTTPRequestHandler):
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
            self._send(PAGE().encode(), 'text/html; charset=utf-8')

    def do_POST(self):  # body = raw image bytes; response = NDJSON stream of events
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.end_headers()

        def emit(ev):
            self.wfile.write((json.dumps(ev) + '\n').encode()); self.wfile.flush()
        try:
            pil = Image.open(io.BytesIO(data)).convert('RGB')
            emit({'type': 'log', 'msg': f'image received {pil.width}x{pil.height}'})
            face = align512(pil, 512)
            emit({'type': 'aligned', 'img': png64(np.asarray(face), 'JPEG'), 'msg': 'face detected + aligned to 512x512 (eyes/mouth landmarks)'})
            with LOCK:
                emit({'type': 'log', 'msg': 'running my comic model (UNet, 8 encoder + 8 decoder blocks)…'})
                t0 = time.time(); out, stages = comic(face); torch.cuda.synchronize()
            emit({'type': 'done', 'comic': png64(out, 'JPEG'), 'stages': stages, 'ms': round((time.time() - t0) * 1000)})
        except Exception as e:
            traceback.print_exc()
            emit({'type': 'error', 'msg': str(e)})

    def log_message(self, *a): pass


print(f'NEURAL PAINTER on http://localhost:{PORT}', flush=True)
ThreadingHTTPServer(('0.0.0.0', PORT), H).serve_forever()
