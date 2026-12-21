"""synpolar.py SPIRAL.txt UY UX OUTDIR: synthetic check of polarstraight.py. Renders perfect-spiral target slices (one ridge per turn;
two ridges per turn at 0 / 0.45 turn; a mix where 50% of turns carry a second ridge), each also warped by a known smooth radial field
(+-8 vox, 3 lobes in theta, 2 in R) and unwarped with that field's inverse, as PGMs for polarstraight.py."""
import sys, os, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
t = open(sys.argv[1]).read().split(); oy, ox = int(t[2]), int(t[3]); pitch, r0, cut, hand = float(t[7]), float(t[9]), float(t[11]), float(t[13])
cy, cx = float(sys.argv[2]) - oy, float(sys.argv[3]) - ox; out = sys.argv[4]; os.makedirs(out, exist_ok=True)
N = 1401; yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
rng = np.random.default_rng(0)
def polar(y, x):
    R = np.hypot(y - cy, x - cx); th = np.mod(np.arctan2(y - cy, x - cx) - np.radians(cut), 2 * np.pi); return R, th
def render(R, th, layers):
    u = (R - r0) / pitch - hand * th / (2 * np.pi); k = np.floor(u); img = np.zeros_like(R)
    for off, keep in layers:
        for kk in (-1, 0, 1):
            on = keep(k + kk)
            img += on * np.exp(-0.5 * ((u - (k + kk + off)) * pitch / 1.5) ** 2)
    return img
def disp(R, th): return 8 * np.sin(3 * th) * np.sin(2 * np.pi * R / 700)       # radial displacement, smooth, |d| <= 8
def save(img, name):
    a = np.clip(40 + 180 * img + rng.normal(0, 12, img.shape), 1, 255).astype(np.uint8); Image.fromarray(a).save(f"{out}/{name}.pgm")
half = lambda k: (np.mod(k * 7919, 2) == 0)
cases = {"one": [(0.0, lambda k: 1.0)], "two": [(0.0, lambda k: 1.0), (0.45, lambda k: 1.0)], "mix": [(0.0, lambda k: 1.0), (0.45, lambda k: half(k).astype(float))]}
R, th = polar(yy, xx)
for name, L in cases.items():
    save(render(R, th, L), f"{name}_perfect")
    # warped: the scan sees the perfect sheet at R + d, i.e. image_w(R, th) = perfect(R - d(R, th)) (approx inverse to first order)
    Rw = R.copy()
    for _ in range(20): Rw = R - disp(Rw, th)                                        # solve Rs + d(Rs) = R for the source radius
    W = render(Rw, th, L); save(W, f"{name}_warped")
    # unwarp with the known field: perfect(R) = W at R + d(R): resample W (an image) bilinearly, like volwarp does
    Rs = R + disp(R, th); ys = cy + Rs * np.sin(th + np.radians(cut)); xs = cx + Rs * np.cos(th + np.radians(cut))
    save(map_coordinates(W, [ys, xs], order=1, cval=0), f"{name}_unwarped")
print("ok")
