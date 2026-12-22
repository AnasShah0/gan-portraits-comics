"""Photo -> comic with saved pix2pix models (training keeps running).
Usage: infer_comic.py photo out.jpg model512.pt [model256.pt]"""
import sys, shutil, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '/mnt/d/gans/scripts')
from align_faces import align


def down(i, o, norm=True): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=not norm),
                                                *([nn.BatchNorm2d(o)] if norm else []), nn.LeakyReLU(.2, True))
def up(i, o, drop=False): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o),
                                               *([nn.Dropout(.5)] if drop else []), nn.ReLU(True))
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


def run(model_path, face, res):
    tmp = tempfile.mktemp(suffix='.pt'); shutil.copy(model_path, tmp)  # copy: training may rewrite it
    G = UNet().cuda().eval(); G.load_state_dict(torch.load(tmp, map_location='cuda'))
    x = torch.from_numpy(np.asarray(face.resize((res, res), Image.Resampling.LANCZOS))).permute(2, 0, 1).float()[None].cuda() / 127.5 - 1
    with torch.no_grad(): y = G(x)[0]
    im = Image.fromarray(((y.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy())
    return im.resize((512, 512), Image.Resampling.LANCZOS)


photo, out, m512 = sys.argv[1:4]
face = align(Image.open(photo), 512)
panels = [('PHOTO (aligned)', face), ('MY MODEL · 512px', run(m512, face, 512))]
if len(sys.argv) > 4: panels.insert(1, ('MY MODEL · 256px', run(sys.argv[4], face, 256)))
W = 512 * len(panels)
canvas = Image.new('RGB', (W, 560), (12, 12, 16)); d = ImageDraw.Draw(canvas)
try: font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 24)
except Exception: font = ImageFont.load_default()
for i, (t, im) in enumerate(panels):
    canvas.paste(im, (512 * i, 48)); d.text((512 * i + 16, 12), t, fill=(0, 230, 255), font=font)
canvas.save(out, quality=93)
panels[-1][1].save(out.replace('.jpg', '_comic.jpg'), quality=95)
print('saved', out)
