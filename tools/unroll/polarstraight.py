"""polarstraight.py SPIRAL_SLICE.pgm SPIRAL.txt UY UX: sheet straightness of a perfect-spiral render. The target slice is unrolled to
polar (theta from the cut, R about the umbilicus, R 60..650); along every theta column the CT ridges (local maxima of the smoothed
profile above Otsu, prominence >= 10) are compared with the target's own sheet lattice R = r0 + pitch (k + hand theta'/2pi + off)
(off: the ridges' circular mean): the RMS of the ridge centres' distance to their nearest target sheet line, in voxels (random:
pitch / sqrt 12). Also by radius band."""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter1d, maximum_filter1d, minimum_filter1d
s = np.array(Image.open(sys.argv[1])).astype(np.float32)
t = open(sys.argv[2]).read().split(); oz, oy, ox = map(int, t[1:4]); pitch, r0, cut, hand = float(t[7]), float(t[9]), float(t[11]), float(t[13])
uy, ux = float(sys.argv[3]), float(sys.argv[4]); cy, cx = uy - oy, ux - ox
th = np.linspace(0, 2 * np.pi, 1440, endpoint=False); R = np.arange(60, 650, 0.5)
Y = cy + R[:, None] * np.sin(np.radians(cut) + th[None]); X = cx + R[:, None] * np.cos(np.radians(cut) + th[None])
ok = (Y >= 0) & (Y < s.shape[0] - 1) & (X >= 0) & (X < s.shape[1] - 1)
p = map_coordinates(s, [Y, X], order=1, cval=0); p[~ok] = 0
v = s[s > 0]; hist, be = np.histogram(v, 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
thr = c_[np.argmax((m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1))]
sm = gaussian_filter1d(p, 2.0, axis=0)
pk = (sm == maximum_filter1d(sm, 9, axis=0)) & (sm > thr) & (sm - minimum_filter1d(sm, 17, axis=0) >= 10) & ok
ir, it = np.nonzero(pk)
u = (R[ir] - r0) / pitch - hand * th[it] / (2 * np.pi)
off = np.angle(np.mean(np.exp(2j * np.pi * u))) / (2 * np.pi); d = (u - off) - np.round(u - off)
print(f"{sys.argv[1]}: {len(d)} ridge points; RMS from the target sheet lines {np.sqrt(np.mean(d ** 2)) * pitch:.2f} vox (pitch {pitch:.1f}, random {pitch / np.sqrt(12):.1f}); "
      f"within 2 vox {(np.abs(d) * pitch < 2).mean():.1%}")
for a, b in ((60, 200), (200, 400), (400, 650)):
    m = (R[ir] >= a) & (R[ir] < b)
    print(f"  R {a}-{b}: RMS {np.sqrt(np.mean(d[m] ** 2)) * pitch:.2f} vox, within 2 vox {(np.abs(d[m]) * pitch < 2).mean():.1%}")
# local straightness: shear the polar image so every target sheet is horizontal (u = R - hand pitch theta'/2pi), then per theta window
# the window's mean profile's ridges are the local sheet lines; each column's ridges are measured against them (multi-ridge turns ok)
uu = np.arange(60 - pitch, 650, 0.5)
Ysh = cy + (uu[:, None] + hand * pitch * th[None] / (2 * np.pi)) * np.sin(np.radians(cut) + th[None])
Xsh = cx + (uu[:, None] + hand * pitch * th[None] / (2 * np.pi)) * np.cos(np.radians(cut) + th[None])
oks = (Ysh >= 0) & (Ysh < s.shape[0] - 1) & (Xsh >= 0) & (Xsh < s.shape[1] - 1) & (uu[:, None] + hand * pitch * th[None] / (2 * np.pi) > 60)
q = map_coordinates(s, [Ysh, Xsh], order=1, cval=0); q[~oks] = np.nan
qs = gaussian_filter1d(np.nan_to_num(q, nan=0), 2.0, axis=0)
for win in (15, 45, 90, 360):
    nw = int(1440 * win / 360); dev = []; coh = []
    for w0 in range(0, 1440 - nw + 1, nw):
        blk = qs[:, w0:w0 + nw]; okb = oks[:, w0:w0 + nw]
        mp = np.where(okb.mean(1) > 0.8, blk.mean(1), 0)
        mk = np.nonzero((mp == maximum_filter1d(mp, 9)) & (mp > thr))[0]
        rows = okb.mean(1) > 0.8
        if rows.sum() > 20: coh.append((blk[rows].mean(1).var(), blk[rows].var(0).mean()))
        if len(mk) < 3: continue
        for j in range(nw):
            col = blk[:, j]; ck = np.nonzero((col == maximum_filter1d(col, 9)) & (col > thr) & (col - minimum_filter1d(col, 17) >= 10) & okb[:, j])[0]
            if not len(ck): continue
            dd = np.abs(ck[:, None] - mk[None, :]).min(1) * 0.5
            dev.append(np.minimum(dd, pitch / 2))
    dev = np.concatenate(dev)
    print(f"  local ({win} deg windows, sheared so sheets are horizontal): ridge RMS from the window's sheet lines {np.sqrt(np.mean(dev ** 2)):.2f} vox, within 2 vox {(dev < 2).mean():.1%}; profile coherence {sum(a for a, b in coh) / sum(b for a, b in coh):.3f}")
