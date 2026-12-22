"""pix2pix networks: UNet generator and 70x70 PatchGAN discriminator (Isola et al., 2017)."""
import torch
import torch.nn as nn


def down(i, o, norm=True):
    """4x4 stride-2 conv: halves the resolution."""
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=not norm),
                         *([nn.BatchNorm2d(o)] if norm else []), nn.LeakyReLU(.2, True))


def up(i, o, drop=False):
    """4x4 stride-2 transposed conv: doubles the resolution."""
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o),
                         *([nn.Dropout(.5)] if drop else []), nn.ReLU(True))


class UNet(nn.Module):
    """8 down blocks (256 -> 1 or 512 -> 2 px), 7 up blocks, skip connections between mirrored blocks.
    Fully convolutional, so the same weights run at 256 and 512."""

    def __init__(self):
        super().__init__()
        c = [64, 128, 256, 512, 512, 512, 512, 512]
        self.d = nn.ModuleList([down(3, 64, False)] + [down(c[i], c[i + 1]) for i in range(6)] +
                               [nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU(True))])
        self.u = nn.ModuleList([up(512, 512, True), up(1024, 512, True), up(1024, 512, True), up(1024, 512),
                                up(1024, 256), up(512, 128), up(256, 64)])
        self.out = nn.Sequential(nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for m in self.d:
            x = m(x); skips.append(x)
        skips = skips[:-1][::-1]
        for m, k in zip(self.u, skips):
            x = torch.cat([m(x), k], 1)
        return self.out(x)


class PatchD(nn.Module):
    """Conditional PatchGAN: sees (photo, comic) and scores every 70x70 patch as real or fake."""

    def __init__(self):
        super().__init__()
        self.m = nn.Sequential(down(6, 64, False), down(64, 128), down(128, 256),
                               nn.Conv2d(256, 512, 4, 1, 1, bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(.2, True),
                               nn.Conv2d(512, 1, 4, 1, 1))

    def forward(self, a, b):
        return self.m(torch.cat([a, b], 1))


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, .02)
    if isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1, .02); nn.init.zeros_(m.bias)
