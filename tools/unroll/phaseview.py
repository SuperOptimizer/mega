"""phaseview.py CTSLICE.pgm Z UMB OUT.png LABEL=PHASE.npy[:PZ0] ...: user-facing overlays of one scan slice (L2 grid), one panel per
phase: CT grey; iso-phase contours (one line per turn, the turn boundaries floor(phi) changes across), coloured by turn number;
the no-data slit along the branch cut (magenta); phase residues (2x2 plaquettes, the wrapped phase circulating +-1) as large
red / blue circles; circles about the umbilicus whose holonomy is not +-1 (the turn does not close) dashed yellow, with the
count in the title. Crop: 1400 x 1400 about the umbilicus."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
ct = np.array(Image.open(sys.argv[1])).astype(np.float32); Z = int(sys.argv[2]); U = np.loadtxt(sys.argv[3]); out = sys.argv[4]
uy, ux = np.interp(Z, U[:, 0], U[:, 1]), np.interp(Z, U[:, 0], U[:, 2])
R = 700; y0, x0 = int(uy) - R, int(ux) - R
c = ct[y0:y0 + 2 * R, x0:x0 + 2 * R]
lo, hi = np.percentile(c[c > 0], [1, 99.5]); g = (np.clip((c - lo) / (hi - lo), 0, 1) * 170).astype(np.uint8)
def wrap(d): return d - np.round(d)
try: font = ImageFont.load_default(size=30); small = ImageFont.load_default(size=24)
except Exception: font = small = ImageFont.load_default()
panels = []
import colorsys
pal = np.array([[int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.618034) % 1, 1, 1)] for i in range(512)], np.uint8)   # saturated, neighbours far apart in hue
for spec in sys.argv[5:]:
    name, rest = spec.split("=", 1); path, pz0 = (rest.split(":") + ["1520"])[:2]
    P = np.load(path, mmap_mode="r"); k = Z // 2 - int(pz0)
    f = P[k].astype(np.float32) / 128; f[P[k] == -32768] = np.nan
    hy0, hx0 = y0 // 2, x0 // 2
    fh = f[hy0:hy0 + R, hx0:hx0 + R]
    up = np.kron(fh, np.ones((2, 2), np.float32))
    img = np.stack([g, g, g], -1).copy()
    tn = np.floor(up)
    edge = np.zeros(up.shape, bool)
    ok = np.isfinite(up)
    e1 = ok[:, 1:] & ok[:, :-1] & (tn[:, 1:] != tn[:, :-1]); e2 = ok[1:] & ok[:-1] & (tn[1:] != tn[:-1])
    edge[:, 1:] |= e1; edge[1:] |= e2
    ti = np.where(ok, tn, 0).astype(int) % 512
    from scipy.ndimage import grey_dilation
    edge3 = grey_dilation(edge.astype(np.uint8), size=(3, 3)).astype(bool)
    tid = grey_dilation(np.where(edge, ti, -1), size=(3, 3))
    m = edge3 & (tid >= 0)
    img[m] = pal[tid[m]]
    # slit: NaN inside the scroll (no-data cells with phase on both sides within 40 px vertically)
    nan = ~ok
    inside = np.zeros_like(nan)
    for s in (20, 40):
        inside |= nan & np.roll(ok, s, 0) & np.roll(ok, -s, 0)
    img[inside] = [255, 0, 255]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    # residues on the half-res grid
    dy = wrap(np.diff(fh, axis=0)); dx = wrap(np.diff(fh, axis=1))
    r = dx[:-1, :] + dy[:, 1:] - dx[1:, :] - dy[:, :-1]
    rr = np.where(np.isfinite(r), np.round(r), 0)
    for (yy, xx) in np.argwhere(rr != 0):
        col = (255, 40, 40) if rr[yy, xx] > 0 else (60, 140, 255)
        cy, cx = 2 * yy + 1, 2 * xx + 1
        dr.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], outline=col, width=5)
    # holonomy circles
    NT = 4096; th = np.linspace(-np.pi, np.pi, NT + 1)[:-1]; bad = 0; tot = 0
    for rad in range(60, 700, 20):
        v = map_coordinates(f, [uy / 2 + rad / 2 * np.sin(th), ux / 2 + rad / 2 * np.cos(th)], order=0, mode="constant", cval=np.nan)
        gd = np.isfinite(v)
        if gd.mean() < 0.9: continue
        idx = np.nonzero(gd)[0]
        if np.diff(np.append(idx, idx[0] + NT)).max() > NT // 90: continue
        w = v[gd]; hol = int(round(np.sum(wrap(np.diff(np.append(w, w[0]))))))
        tot += 1
        if abs(hol) != 1:
            bad += 1
            for t0 in np.arange(0, 2 * np.pi, 0.12):
                dr.arc([R - rad, R - rad, R + rad, R + rad], np.degrees(t0), np.degrees(t0 + 0.06), fill=(255, 230, 0), width=3)
    dr.rectangle([0, 0, 2 * R, 84], fill=(0, 0, 0))
    dr.text((14, 8), name, fill=(255, 255, 255), font=font)
    dr.text((14, 46), f"residues {int((rr != 0).sum())}   turns not closing {bad} of {tot} circles", fill=(255, 230, 0), font=small)
    panels.append(im)
Wt = len(panels) * 2 * R + (len(panels) - 1) * 16
leg = Image.new("RGB", (Wt, 100), (255, 255, 255)); ld = ImageDraw.Draw(leg)
ld.text((14, 12), "grey: CT   coloured lines: iso-phase, one line per turn (colour = turn number)   magenta: no-data slit at the branch cut", fill=(0, 0, 0), font=small)
ld.text((14, 52), "red / blue circles: phase residues +1 / -1   dashed yellow: a circle about the umbilicus whose turn does not close (holonomy not +-1)", fill=(0, 0, 0), font=small)
o = Image.new("RGB", (Wt, 2 * R + 100), (255, 255, 255))
for i, p in enumerate(panels): o.paste(p, (i * (2 * R + 16), 0))
o.paste(leg, (0, 2 * R)); o.save(out)
print(out, o.size)
