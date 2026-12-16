"""teach25d.py MODELDIR LAYERS OUT [--stride S] [--reverse] [--batch B]: the published PHerc1667 2.5D ink model (scrollprize/
PHerc.1667-iteration-N, MIT; ResNet3D-50 encoder, z-max per stage, 2D U-Net decoder; model card: input 62 layers x 256^2 at 2.4 um,
clip(u8, 0, 200) / 255, sigmoid logits at 1/4 resolution) over a rendered surface volume, as the reference PyTorch (no transformers:
the card's architecture vendored, weights from MODELDIR/model.safetensors, 338 tensors).
LAYERS: a zarr or .npy of u8 [62][H][W] (layer 0 = the card's first layer; --reverse flips it, as the card's iteration-0 needs on l_2).
Zeros are outside the surface: a 256^2 window with any zero pixel in its middle layer is skipped (the card's fmask rule).
Windows 256 at stride S (default 128), the logits' sigmoid bilinearly upsampled x4 and averaged where windows overlap.
OUT: OUT.npy (float32 [H][W], NaN where no window) and OUT.png (u8, 0 where no window)."""
import os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

a = sys.argv
MD, LP, OUT = a[1], a[2], a[3]
S = int(a[a.index("--stride") + 1]) if "--stride" in a else 128
B = int(a[a.index("--batch") + 1]) if "--batch" in a else 4
W = 256

def c3(i, o, s=1): return nn.Conv3d(i, o, 3, s, 1, bias=False)
def c1(i, o, s=1): return nn.Conv3d(i, o, 1, s, bias=False)
class Bott(nn.Module):
    def __init__(s, i, p, st=1, ds=None):
        super().__init__()
        s.conv1, s.bn1, s.conv2, s.bn2 = c1(i, p), nn.BatchNorm3d(p), c3(p, p, st), nn.BatchNorm3d(p)
        s.conv3, s.bn3, s.downsample = c1(p, 4 * p), nn.BatchNorm3d(4 * p), ds
    def forward(s, x):
        o = F.relu(s.bn1(s.conv1(x))); o = F.relu(s.bn2(s.conv2(o))); o = s.bn3(s.conv3(o))
        return F.relu(o + (s.downsample(x) if s.downsample is not None else x))
class R3D(nn.Module):
    def __init__(s):
        super().__init__()
        s.ip = 64
        s.conv1, s.bn1 = nn.Conv3d(1, 64, (7, 7, 7), (1, 2, 2), (3, 3, 3), bias=False), nn.BatchNorm3d(64)
        s.layer1, s.layer2, s.layer3, s.layer4 = s.mk(64, 3, 1), s.mk(128, 4, 2), s.mk(256, 6, 2), s.mk(512, 3, 2)
    def mk(s, p, n, st):
        ds = nn.Sequential(c1(s.ip, 4 * p, st), nn.BatchNorm3d(4 * p)) if st != 1 or s.ip != 4 * p else None
        L = [Bott(s.ip, p, st, ds)]; s.ip = 4 * p
        return nn.Sequential(*L, *[Bott(s.ip, p) for _ in range(1, n)])
    def forward(s, x):
        x = F.max_pool3d(F.relu(s.bn1(s.conv1(x))), (1, 3, 3), (1, 2, 2), (0, 1, 1))
        x1 = s.layer1(x); x2 = s.layer2(x1); x3 = s.layer3(x2); return [x1, x2, x3, s.layer4(x3)]
class Dec(nn.Module):
    def __init__(s, d=(256, 512, 1024, 2048)):
        super().__init__()
        s.convs = nn.ModuleList([nn.Sequential(nn.Conv2d(d[i] + d[i - 1], d[i - 1], 3, 1, 1, bias=False), nn.BatchNorm2d(d[i - 1]), nn.ReLU())
                                 for i in range(1, len(d))])
        s.logit = nn.Conv2d(d[0], 1, 1)
    def forward(s, f):
        for i in range(len(f) - 1, 0, -1):
            f[i - 1] = s.convs[i - 1](torch.cat([f[i - 1], F.interpolate(f[i], scale_factor=2, mode="bilinear")], 1))
        return s.logit(f[0])
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.backbone, s.decoder = R3D(), Dec()
    def forward(s, x): return s.decoder([f.max(2)[0] for f in s.backbone(x)])

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = Net(); sd = load_file(MD + "/model.safetensors")
miss = net.load_state_dict(sd, strict=True); net = net.eval().to(dev)
if LP.endswith(".npy"): v = np.load(LP, mmap_mode="r")
else:
    import zarr; v = zarr.open(LP, mode="r")
v = np.asarray(v[:])
assert v.dtype == np.uint8 and v.ndim == 3 and v.shape[0] == 62, (v.dtype, v.shape)
if "--reverse" in a: v = v[::-1]
D, H, Wd = v.shape
Hp, Wp = max(-(-H // W) * W, W), max(-(-Wd // W) * W, W)
vp = np.zeros((D, Hp, Wp), np.uint8); vp[:, :H, :Wd] = v
mid = vp[D // 2] > 0
acc = np.zeros((Hp, Wp), np.float32); cnt = np.zeros((Hp, Wp), np.float32)
pos = [(y, x) for y in range(0, Hp - W + 1, S) for x in range(0, Wp - W + 1, S) if mid[y:y + W, x:x + W].all()]
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(pos), B):
        pb = pos[i:i + B]
        x = torch.from_numpy(np.stack([vp[:, y:y + W, x_:x_ + W] for y, x_ in pb])[:, None]).to(dev).float().clamp_(0, 200) / 255
        p = F.interpolate(torch.sigmoid(net(x)), scale_factor=4, mode="bilinear").squeeze(1).cpu().numpy()
        for (y, x_), q in zip(pb, p): acc[y:y + W, x_:x_ + W] += q; cnt[y:y + W, x_:x_ + W] += 1
pr = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)[:H, :Wd].astype(np.float32)
np.save(OUT + ".npy", pr)
try:
    import cv2; cv2.imwrite(OUT + ".png", np.nan_to_num(pr * 255).clip(0, 255).astype(np.uint8))
except ImportError:
    from PIL import Image; Image.fromarray(np.nan_to_num(pr * 255).clip(0, 255).astype(np.uint8)).save(OUT + ".png")
print(f"teach25d: {LP} [{D}][{H}][{Wd}]{' reversed' if '--reverse' in a else ''}: {len(pos)} windows at stride {S}, "
      f"{time.time() - t0:.1f} s on {dev}; {np.isfinite(pr).mean():.3f} covered, mean ink {np.nanmean(pr):.3f}")
