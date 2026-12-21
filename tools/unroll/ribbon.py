"""ribbon.py ZARR_L0 SEGDIR OUT [ROWS] : real-data ceiling for polarstraight's profile coherence. Along a published sheet (tifxyz),
CT is sampled along the surface normal (t = -40..40 vox at 0.5) for every point of a grid row, giving an image whose sheets are
horizontal where the mesh is right (the 'correct unroll' of that ribbon). The same window statistics as polarstraight.py are then
computed: profile coherence (variance of the window's mean profile / mean column variance) and ridge RMS from the window's lines,
for windows of 92 / 275 / 550 / 1100 vox of arc (15 / 45 / 90 / 180 deg at R 350). Reported for all t and for |t| >= 8 (neighbour
sheets only, the mesh's own sheet excluded)."""
import sys, os, json, subprocess, numpy as np
import tifffile
from scipy.ndimage import map_coordinates, gaussian_filter1d, maximum_filter1d, minimum_filter1d, gaussian_filter
Z, seg, out = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
X = tifffile.imread(f"{seg}/x.tif").astype(np.float64); Y = tifffile.imread(f"{seg}/y.tif").astype(np.float64); Zs = tifffile.imread(f"{seg}/z.tif").astype(np.float64)
ok = (X > 0) & np.isfinite(X) & (X != -1)
P = np.stack([Zs, Y, X], -1)                                  # z y x, L0 voxels
# grid axis that runs along the winding: the one with the smaller z change per step
dzc = np.nanmedian(np.abs(np.diff(Zs, axis=1))[ok[:, 1:] & ok[:, :-1]]); dzr = np.nanmedian(np.abs(np.diff(Zs, axis=0))[ok[1:] & ok[:-1]])
if dzr < dzc: P = P.transpose(1, 0, 2); ok = ok.T
H, W = ok.shape; print(f"{seg}: grid {H}x{W}, along-winding axis = columns; dz/step col {min(dzc, dzr):.2f} row {max(dzc, dzr):.2f}")
# normals from the grid tangents, smoothed
Ps = np.stack([gaussian_filter(np.where(ok, P[..., i], 0), 2) / np.maximum(gaussian_filter(ok.astype(float), 2), 1e-6) for i in range(3)], -1)
tu = np.gradient(Ps, axis=1); tv = np.gradient(Ps, axis=0); n = np.cross(tu, tv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
rows = [int(r) for r in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(H // 6, H, H // 6))[:5]
t = np.arange(-40, 40.01, 0.5); res = {}
for r in rows:
    cols = np.nonzero(ok[r])[0]
    if len(cols) < 100: continue
    # longest run of valid columns
    br = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1); cols = max(br, key=len)
    p = P[r, cols]; nn = n[r, cols]
    seglen = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seglen)])
    ss = np.arange(0, s[-1], 1.0)                              # 1 vox along the sheet
    pi = np.stack([np.interp(ss, s, p[:, i]) for i in range(3)], -1); ni = np.stack([np.interp(ss, s, nn[:, i]) for i in range(3)], -1)
    ni /= np.linalg.norm(ni, axis=1, keepdims=True)
    q = pi[None] + t[:, None, None] * ni[None]
    lo = np.floor(q.reshape(-1, 3).min(0)).astype(int) - 2; hi = np.ceil(q.reshape(-1, 3).max(0)).astype(int) + 2; sh = hi - lo
    if np.prod(sh) > 1.5e9: print(f"row {r}: box too big {sh}"); continue
    f = f"{out}/box.u8"
    subprocess.run([os.environ.get("VOLWARP", "nwc/build/examples/volwarp"), "dump", Z, *map(str, lo), *map(str, sh), f], check=True, capture_output=True)
    V = np.fromfile(f, np.uint8).reshape(sh).astype(np.float32); os.remove(f)
    img = map_coordinates(V, (q - lo).transpose(2, 0, 1), order=1, cval=0)   # [t, s]
    res[r] = img; np.save(f"{out}/ribbon_r{r}.npy", img.astype(np.uint8))
    print(f"row {r}: {img.shape[1]} vox of sheet, box {sh.tolist()}")
v = np.concatenate([im[im > 0] for im in res.values()]); hist, be = np.histogram(v, 128); c_ = (be[:-1] + be[1:]) / 2
w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_); thr = c_[np.argmax((m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1))]
for excl in (0, 8):
    tm = np.abs(t) >= excl
    for L in (92, 275, 550, 1100):
        coh = []; dev = []
        for im in res.values():
            qs = gaussian_filter1d(im, 2.0, axis=0)
            for w0 in range(0, im.shape[1] - L + 1, L):
                blk = qs[:, w0:w0 + L]; okb = im[:, w0:w0 + L] > 0
                rws = (okb.mean(1) > 0.8) & tm
                if rws.sum() < 20: continue
                coh.append((blk[rws].mean(1).var(), blk[rws].var(0).mean()))
                mp = np.where(rws, blk.mean(1), 0); mk = np.nonzero((mp == maximum_filter1d(mp, 9)) & (mp > thr))[0]
                if not len(mk): continue
                for j in range(L):
                    col = blk[:, j]; ck = np.nonzero((col == maximum_filter1d(col, 9)) & (col > thr) & (col - minimum_filter1d(col, 17) >= 10) & rws)[0]
                    if len(ck): dev.append(np.minimum(np.abs(ck[:, None] - mk[None]).min(1) * 0.5, 11))
        if not coh: continue
        dev = np.concatenate(dev) if dev else np.zeros(1)
        print(f"  |t|>={excl}: {L} vox windows ({len(coh)}): profile coherence {sum(a for a, b in coh) / sum(b for a, b in coh):.3f}; ridge RMS {np.sqrt(np.mean(dev ** 2)):.2f} vox, within 2 vox {(dev < 2).mean():.1%}")
