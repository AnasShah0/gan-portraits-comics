"""pix2pix (UNet-256 + PatchGAN) on face2comics: photo -> comic, same identity.
Live previews: runs/p2p/latest.jpg (rows: input | output | target), latest.txt
"""
import os, sys, glob, time, random, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = '/mnt/d/gans'
RES = int(os.environ.get('RES', 256))
DATA = f'{ROOT}/data/face2comics/{RES}'
VGG_W = float(os.environ.get('VGG_W', 0))          # perceptual loss weight (sharper lines)
OUT = f'{ROOT}/runs/' + os.environ.get('OUT_NAME', 'p2p')
NAMES_FILE = os.environ.get('NAMES_FILE')          # optional: only train on these pairs (clean.txt)
INIT_G, INIT_D = os.environ.get('INIT_G'), os.environ.get('INIT_D')  # optional: start from a trained model
MOUTH_W = float(os.environ.get('MOUTH_W', 0))      # keep the photo's mouth shape (smile) in the output
EPOCHS = int(os.environ.get('EPOCHS', 40))
AUG = int(os.environ.get('AUG', 0))                # 1: strong augmentation (lighting/colour/blur/noise + rotation/zoom)
BATCH, LR, L1W = int(os.environ.get('BATCH', 16)), float(os.environ.get('LR', 2e-4)), 100.0
os.makedirs(f'{OUT}/progress', exist_ok=True)
dev = 'cuda'
torch.backends.cudnn.benchmark = True

# ---------------- data ----------------
names = sorted(os.path.basename(p) for p in glob.glob(f'{DATA}/A/*.jpg'))
names = [n for n in names if os.path.exists(f'{DATA}/B/{n}')]
random.Random(0).shuffle(names)
val_names, train_names = names[:13], names[13:]  # 13 held-out + 3 own photos = 16 preview faces
if NAMES_FILE:
    clean = set(open(NAMES_FILE).read().split())
    train_names = [n for n in train_names if n in clean]
print(f'pairs: {len(names)}  train {len(train_names)}', flush=True)

def load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert('RGB'))).permute(2, 0, 1).float() / 127.5 - 1

class Pairs(Dataset):
    def __init__(s, n, aug): s.n, s.aug = n, aug
    def __len__(s): return len(s.n)
    def __getitem__(s, i):
        a, b = load(f'{DATA}/A/{s.n[i]}'), load(f'{DATA}/B/{s.n[i]}')
        if s.aug and AUG:  # same rotation / zoom / shift / flip for photo and comic
            ab = torch.cat([a, b])
            sc = 1 / random.uniform(1.0, 1.2)
            r = math.radians(random.uniform(-10, 10)) if random.random() < .5 else 0.0
            tx, ty = random.uniform(-(1 - sc), 1 - sc), random.uniform(-(1 - sc), 1 - sc)
            th = torch.tensor([[sc * math.cos(r), -sc * math.sin(r), tx], [sc * math.sin(r), sc * math.cos(r), ty]])
            ab = F.grid_sample(ab[None], F.affine_grid(th[None], (1, 6, RES, RES), align_corners=False),
                               mode='bilinear', padding_mode='reflection', align_corners=False)[0]
            if random.random() < .5: ab = ab.flip(2)
            a, b = ab[:3], ab[3:]
        elif s.aug:
            ab = torch.cat([a, b])
            ab = F.interpolate(ab[None], size=RES * 286 // 256, mode='bilinear', align_corners=False)[0]
            x, y = random.randint(0, RES * 30 // 256), random.randint(0, RES * 30 // 256)
            ab = ab[:, y:y + RES, x:x + RES]
            if random.random() < .5: ab = ab.flip(2)
            a, b = ab[:3], ab[3:]
        return a, b

dl = DataLoader(Pairs(train_names, True), BATCH, shuffle=True, num_workers=6,
                drop_last=True, pin_memory=True, persistent_workers=True)
VA = torch.stack([load(f'{DATA}/A/{n}') for n in val_names]).to(dev)
VB = torch.stack([load(f'{DATA}/B/{n}') for n in val_names]).to(dev)
EXTRA = [p for p in sys.argv[1:] if os.path.exists(p)]  # own aligned photos for preview
VX = torch.stack([F.interpolate(load(p)[None], size=RES, mode='bilinear', align_corners=False)[0]
                  for p in EXTRA]).to(dev) if EXTRA else None

_ly, _lx = torch.meshgrid(torch.linspace(-1, 1, RES), torch.linspace(-1, 1, RES), indexing='ij')
_ly, _lx = _ly.to(dev)[None, None], _lx.to(dev)[None, None]


def jitter(a, p=0.85):  # photo only: random exposure, colour cast, side light, blur, noise (real-camera conditions)
    n = a.shape[0]
    r = lambda lo, hi: torch.rand(n, 1, 1, 1, device=a.device) * (hi - lo) + lo
    x = ((a + 1) / 2).clamp(1e-4, 1) ** r(.7, 1.5)                       # gamma
    x = x * torch.cat([r(.88, 1.12), r(.95, 1.05), r(.88, 1.12)], 1)     # colour temperature
    g = x.mean(1, keepdim=True); x = g + (x - g) * r(.6, 1.3)            # saturation
    m = x.mean((1, 2, 3), keepdim=True); x = m + (x - m) * r(.75, 1.3)   # contrast
    x = x * r(.7, 1.3)                                                   # brightness
    th = r(0, 6.2832); x = x * (1 + r(0, .45) * (th.cos() * _lx + th.sin() * _ly))  # light from one side
    bl = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
    x = x + (r(0, 1) < .4).float() * r(.3, 1) * (bl - x)                 # slight blur
    x = x + torch.randn_like(x) * r(0, .03)                              # sensor noise
    x = x.clamp(0, 1) * 2 - 1
    return torch.where(r(0, 1) < p, x, a)


# ---------------- models ----------------
def down(i, o, norm=True): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=not norm),
                                                *( [nn.BatchNorm2d(o)] if norm else []), nn.LeakyReLU(.2, True))
def up(i, o, drop=False): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o),
                                               *( [nn.Dropout(.5)] if drop else []), nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s):
        super().__init__()
        c = [64, 128, 256, 512, 512, 512, 512, 512]
        s.d = nn.ModuleList([down(3, 64, False)] + [down(c[i], c[i + 1]) for i in range(6)] +
                            [nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU(True))])
        s.u = nn.ModuleList([up(512, 512, True), up(1024, 512, True), up(1024, 512, True), up(1024, 512),
                             up(1024, 256), up(512, 128), up(256, 64)])
        s.out = nn.Sequential(nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Tanh())
    def forward(s, x):
        sk = []
        for m in s.d: x = m(x); sk.append(x)
        sk = sk[:-1][::-1]
        for m, k in zip(s.u, sk): x = torch.cat([m(x), k], 1)
        return s.out(x)

class PatchD(nn.Module):
    def __init__(s):
        super().__init__()
        s.m = nn.Sequential(down(6, 64, False), down(64, 128), down(128, 256),
                            nn.Conv2d(256, 512, 4, 1, 1, bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(.2, True),
                            nn.Conv2d(512, 1, 4, 1, 1))
    def forward(s, a, b): return s.m(torch.cat([a, b], 1))

def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.normal_(m.weight, 0, .02)
    if isinstance(m, nn.BatchNorm2d): nn.init.normal_(m.weight, 1, .02); nn.init.zeros_(m.bias)

G, D = UNet().to(dev), PatchD().to(dev)
G.apply(init); D.apply(init)
oG = torch.optim.Adam(G.parameters(), LR, betas=(.5, .999))
oD = torch.optim.Adam(D.parameters(), LR, betas=(.5, .999))
half = EPOCHS // 2
EXT = int(os.environ.get('EXTEND_FROM', 0))  # continue an old run: restart at half LR, decay to 0 by EPOCHS
def lam(e):
    if EXT and e >= EXT: return 0.5 * (1.0 - (e - EXT) / (EPOCHS - EXT + 1))
    return 1.0 if e < half else 1.0 - (e - half) / (EPOCHS - half + 1)
sG, sD = torch.optim.lr_scheduler.LambdaLR(oG, lam), torch.optim.lr_scheduler.LambdaLR(oD, lam)
start = 0
if INIT_G and not os.path.exists(f'{OUT}/ckpt.pt'):
    G.load_state_dict(torch.load(INIT_G, map_location=dev))
    if INIT_D: D.load_state_dict(torch.load(INIT_D, map_location=dev)['D'])
    print('init from', INIT_G, INIT_D, flush=True)


_yy, _xx = torch.meshgrid(torch.arange(128.), torch.arange(128.), indexing='ij')
MMASK = torch.exp(-(((_yy - 91) / 18) ** 2 + ((_xx - 64) / 34) ** 2))[None, None].to(dev)  # soft mouth area
SOB = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], [[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float, device=dev)


def mouth(x):  # edge directions around the mouth (shape of lips/smile), not colour or brightness
    g = F.avg_pool2d(0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3], RES // 128)
    e = F.conv2d(g, SOB, padding=1)
    e = e / (e.norm(dim=1, keepdim=True) + 0.1)  # direction of edges, independent of contrast
    return e * MMASK


MFULL = F.interpolate(MMASK, size=RES, mode='bilinear', align_corners=False)
L1MAP = 1 - 0.8 * MFULL
VGG = torch.jit.load(f'{ROOT}/weights/vgg16.pt').eval().to(dev) if VGG_W else None


def vfeat(x):  # LPIPS features; the torchscript edits its input in place -> clone
    if x.shape[-1] > 256: x = F.interpolate(x, size=256, mode='area')  # 512 VGG is too slow on a capped GPU
    return VGG(((x + 1) * 127.5).clone(), resize_images=False, return_lpips=True)
ck = f'{OUT}/ckpt.pt'
if os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    G.load_state_dict(s['G']); D.load_state_dict(s['D']); oG.load_state_dict(s['oG']); oD.load_state_dict(s['oD'])
    start = s['epoch'] + 1
    for _ in range(start): sG.step(); sD.step()
    print('resumed at epoch', start, flush=True)
mse = nn.MSELoss()  # LSGAN

def to_img(t): return ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()

PIN = torch.cat([VA, VX]) if VX is not None else VA  # 16 fixed input photos


def grid16(t):  # 16 images -> 8x2 grid
    ims = [to_img(x) for x in t]
    ims += [np.full((RES, RES, 3), 20, np.uint8)] * (16 - len(ims))
    return Image.fromarray(np.concatenate([np.concatenate(ims[:8], 1), np.concatenate(ims[8:16], 1)], 0))


grid16(PIN).save(f'{OUT}/inputs.jpg', quality=90)   # the photos we feed in
grid16(VB).save(f'{OUT}/targets.jpg', quality=90)   # correct comics (own photos have none)
torch.manual_seed(1); VAJ = jitter(VA, 1.0)        # the same held-out photos under fixed hard lighting
grid16(VAJ).save(f'{OUT}/inputs_aug.jpg', quality=90)


@torch.no_grad()
def val(ep):  # held-out error: normal photos and hard-lighting photos (lower = closer to the correct comic)
    G.eval(); c, j = F.l1_loss(G(VA), VB).item(), F.l1_loss(G(VAJ), VB).item(); G.train()
    with open(f'{OUT}/val.csv', 'a') as f: f.write(f'{ep},{c:.4f},{j:.4f}\n')
    print(f'VAL epoch {ep}  clean {c:.4f}  hard {j:.4f}', flush=True)


@torch.no_grad()
def preview(tag, keep=False):
    G.eval(); im = grid16(G(PIN)); G.train()
    im.save(f'{OUT}/latest.jpg', quality=90)
    if keep: im.save(f'{OUT}/progress/{tag}.jpg', quality=88)
    with open(f'{OUT}/latest.txt', 'w') as f: f.write(tag)

it = start * len(dl)
if start == 0: preview('epoch 0 (untrained)', keep=False); Image.open(f'{OUT}/latest.jpg').save(f'{OUT}/progress/epoch000.jpg')
if start == 0: val(0)
for ep in range(start, EPOCHS):
    t0 = time.time()
    for a, b in dl:
        a, b = a.to(dev, non_blocking=True), b.to(dev, non_blocking=True)
        ain = jitter(a) if AUG else a  # the mouth loss below still uses the clean photo
        with torch.autocast('cuda', torch.bfloat16):
            fake = G(ain)
            # D
            pr, pf = D(ain, b), D(ain, fake.detach())
            lD = .5 * (mse(pr.float(), torch.ones_like(pr, dtype=torch.float)) +
                       mse(pf.float(), torch.zeros_like(pf, dtype=torch.float)))
        oD.zero_grad(set_to_none=True); lD.backward(); oD.step()
        with torch.autocast('cuda', torch.bfloat16):
            pf = D(ain, fake)
            lgan = mse(pf.float(), torch.ones_like(pf, dtype=torch.float))
            if MOUTH_W:  # around the mouth: style from the comic counts less, shape from the photo counts more
                l1 = (F.l1_loss(fake.float(), b, reduction='none') * L1MAP).mean()
                lm = F.l1_loss(mouth(fake.float()), mouth(a))
                lG = lgan + L1W * l1 + MOUTH_W * lm
            else:
                l1 = F.l1_loss(fake.float(), b); lm = torch.zeros(())
                lG = lgan + L1W * l1
        lv = torch.zeros(())
        if VGG_W:  # perceptual loss vs the comic; inside the mouth area compare with itself (no pull to the comic's mouth)
            ff = fake.float(); tgt = b * (1 - MFULL) + ff.detach() * MFULL
            lv = (vfeat(ff) - vfeat(tgt)).square().sum(1).mean(); lG = lG + VGG_W * lv
        oG.zero_grad(set_to_none=True); lG.backward(); oG.step()
        it += 1
        if it % 50 == 0:
            with open(f'{OUT}/loss.csv', 'a') as f:
                f.write(f'{it},{ep},{lD.item():.4f},{lgan.item():.4f},{l1.item():.4f}\n')
            with open(f'{OUT}/status.json', 'w') as f:
                f.write(f'{{"epoch":{ep},"epochs":{EPOCHS},"it":{it},"per_epoch":{len(dl)},'
                        f'"spit":{(time.time() - t0) / ((it - ep * len(dl)) or 1):.4f},"t":{time.time():.0f}}}')
            print(f'ep {ep} it {it} D {lD.item():.3f} Ggan {lgan.item():.3f} L1 {l1.item():.4f} mouth {lm.item():.4f} vgg {lv.item():.4f} '
                  f'{(time.time() - t0) / ((it - ep * len(dl)) or 1):.3f}s/it', flush=True)
        if it % 100 == 0: preview(f'epoch {ep + 1}/{EPOCHS} | step {it - ep * len(dl)}/{len(dl)}')
    sG.step(); sD.step()
    torch.save({'G': G.state_dict(), 'D': D.state_dict(), 'oG': oG.state_dict(), 'oD': oD.state_dict(),
                'epoch': ep}, ck)
    torch.save(G.state_dict(), f'{OUT}/G_epoch{ep:03d}.pt' if ep % 5 == 4 else f'{OUT}/G_latest.pt')
    torch.save(G.state_dict(), f'{OUT}/G_latest.pt')
    preview(f'epoch{ep + 1:03d}', keep=True); val(ep + 1)
    with open(f'{OUT}/latest.txt', 'w') as f: f.write(f'epoch {ep + 1}/{EPOCHS} done')
    print(f'=== epoch {ep} done in {time.time() - t0:.0f}s', flush=True)
print('TRAINING DONE', flush=True)
os._exit(0)  # DataLoader workers otherwise keep the process alive
