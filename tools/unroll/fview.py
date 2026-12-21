"""fview.py CHAINDIR PHASE.npy PZ0 UMB Z0 Y0 X0 ZC Y1 X1 SIZE OUT.png [VOLWARP]: traced fibres on a CT slice. Left: CT; right: CT with
iso-phase lines (thin white, one per turn) and the chains passing within 2 voxels of slice ZC, each point coloured by the fibre's
spiral-coordinate residual against its own median (H: S - dtheta/2pi; blue -0.5 .. white 0 .. red +0.5 turn): a fibre that stays on
one sheet of the phase is white along its length; a colour change along a fibre is where fibre and phase disagree. Crop Y1 X1 SIZE^2."""
import sys, subprocess, os, numpy as np
from PIL import Image, ImageDraw, ImageFont
a = sys.argv
cd = a[1]; P = np.load(a[2], mmap_mode="r"); pz0 = int(a[3]); U = np.loadtxt(a[4]); Z0, Y0, X0, ZC, Y1, X1, SZ = map(int, a[5:12]); out = a[12]
VW = a[13] if len(a) > 13 else "nwc/build/examples/volwarp"; HAND = 1.0
f = out + ".u8"; subprocess.run([VW, "dump", os.environ.get("CTA", "p0332/ct/2"), str(ZC), str(Y1), str(X1), "1", str(SZ), str(SZ), f], check=True)
ct = np.fromfile(f, np.uint8).reshape(SZ, SZ).astype(float); os.remove(f)
lo, hi = np.percentile(ct, [1, 99.5]); g = np.clip((ct - lo) / (hi - lo), 0, 1) * 230
ph = P[int(round(ZC / 2)) - pz0].astype(np.float32); bad = ph == -32768; ph /= 128; ph[bad] = np.nan
yy, xx = np.mgrid[Y1:Y1 + SZ, X1:X1 + SZ]; pv = ph[np.clip(yy // 2, 0, ph.shape[0] - 1), np.clip(xx // 2, 0, ph.shape[1] - 1)]
fl = np.floor(np.nan_to_num(pv, nan=-99)); edge = np.zeros_like(fl, bool); edge[:, 1:] |= fl[:, 1:] != fl[:, :-1]; edge[1:] |= fl[1:] != fl[:-1]
A = np.stack([g, g, g], -1); B = A * 0.8; B[edge] = (150, 255, 150)
z = np.load(f"{cd}/chains.npz"); pts, off = z["pts"], z["off"]
uy = np.interp(ZC, U[:, 0], U[:, 1]); ux = np.interp(ZC, U[:, 0], U[:, 2])
n = 0
for k in range(len(off) - 1):
    t = pts[off[k]:off[k + 1]]
    if len(t) < 30: continue
    near = np.abs(t[:, 0] + Z0 - ZC) <= 2
    if not near.any(): continue
    q = t + np.array([Z0, Y0, X0])
    th = np.arctan2(q[:, 1] - uy, q[:, 2] - ux)
    hp = np.round(q / 2).astype(int); hp[:, 0] -= pz0; hp = np.clip(hp, 0, np.array(P.shape) - 1)
    pp = P[hp[:, 0], hp[:, 1], hp[:, 2]].astype(np.float32) / 128
    r = pp + HAND * np.mod(th, 2 * np.pi) / (2 * np.pi) - HAND * np.unwrap(th) / (2 * np.pi)
    r -= np.median(r)
    yy_, xx_ = np.round(q[near, 1] - Y1).astype(int), np.round(q[near, 2] - X1).astype(int)
    ok = (yy_ >= 0) & (yy_ < SZ) & (xx_ >= 0) & (xx_ < SZ)
    if not ok.any(): continue
    n += 1
    c = np.clip(r[near][ok] / 0.5, -1, 1)
    col = np.stack([np.where(c > 0, 255, 255 * (1 + c)), 255 * (1 - np.abs(c)), np.where(c < 0, 255, 255 * (1 - c))], -1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            B[np.clip(yy_[ok] + dy, 0, SZ - 1), np.clip(xx_[ok] + dx, 0, SZ - 1)] = col
img = np.concatenate([A, np.full((SZ, 4, 3), 255), B], 1).astype(np.uint8)
sc = max(1, 1400 // SZ)
im = Image.fromarray(img).resize((img.shape[1] * sc, img.shape[0] * sc), Image.NEAREST)
im2 = Image.new("RGB", (im.width, im.height + 70)); im2.paste(im, (0, 0)); d = ImageDraw.Draw(im2); ft = ImageFont.load_default(size=22)
d.text((10, im.height + 6), f"z {ZC}, crop y {Y1} x {X1} {SZ}^2 ({n} fibres). Right: green = iso-phase turn boundary; fibres coloured by phase drift along the fibre", fill=(255, 255, 255), font=ft)
d.text((10, im.height + 36), "white = fibre stays on one phase sheet; blue/red = phase is -/+0.5 turn off the fibre's median (fibre and phase disagree)", fill=(255, 255, 255), font=ft)
im2.save(out); print(out, im2.size)
