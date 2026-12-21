"""frag6trace.py SEGDIR VOL.u8 D H W OUTDIR [NL]: trace the sheets under a labelled surface one by one, each as its own surface.
Layer 0 = the seg moved to the centre of the papyrus run it lies on. Layer k+1 from layer k: along layer k's own normals (from its
grid), the CT profile t in [-4, 45] (0.5 steps, smoothed; papyrus = Otsu, gaps < 2 vox closed); the run containing t = 0 is layer
k, the next run >= 3 voxels thick beyond it is layer k+1: its centre is the raw offset. The offsets are then made a surface: a 7x7
median, outliers (> 4 vox from it) dropped, a NaN-normalised Gaussian (sigma 2 nodes) fills and smooths; then one snap pass: along
the new surface's normals, the centre of the papyrus run within +-4 vox, smoothed the same way. Grid: every 4th node of the seg's
grid; written at full resolution (bilinear) as OUTDIR/sheet{k}/x,y,z.tif (-1 off) + meta.json. Reports per layer: share of nodes
with a run found, offset from the layer above (p10/p50/p90), roughness (|raw - smoothed| p50/p90). PNGs: z cross-sections."""
import sys, os, json, numpy as np, tifffile
from scipy.ndimage import map_coordinates, median_filter, gaussian_filter, gaussian_filter1d, binary_closing, zoom
a = sys.argv
seg, volf = a[1], a[2]; D, H, W = map(int, a[3:6]); out = a[6]; NL = int(a[7]) if len(a) > 7 else 5
os.makedirs(out, exist_ok=True)
V = np.asarray(np.memmap(volf, np.uint8, "r", shape=(D, H, W)))
X, Y, Z = [tifffile.imread(f"{seg}/{c}.tif").astype(np.float32) for c in "xyz"]
valid = X > 0; S = 4
P = np.stack([Z[::S, ::S], Y[::S, ::S], X[::S, ::S]], -1).astype(np.float64); P[~valid[::S, ::S]] = np.nan
vals = V[::8, ::8, ::8].ravel(); vals = vals[vals > 0]
hist, be = np.histogram(vals, 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
thr = c_[np.argmax((m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1))]
log = open(f"{out}/report.txt", "w")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
say(f"Otsu {thr:.0f}; grid {P.shape[:2]} (every {S} of {X.shape})")
def normals(P):
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0); n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    s = np.sign(np.nanmean(n[..., 1])); return n * s
def runs(P, n, t0, t1):
    m = np.isfinite(P).all(-1) & np.isfinite(n).all(-1); idx = np.nonzero(m)
    st = np.arange(t0, t1 + 0.25, 0.5)
    p0, nn = P[idx], n[idx]; smp = np.empty((len(p0), len(st)), np.float32)
    for b in range(0, len(p0), 100000):
        q = p0[b:b + 100000, None, :] + st[None, :, None] * nn[b:b + 100000, None, :]
        smp[b:b + 100000] = map_coordinates(V, q.reshape(-1, 3).T, order=1, mode="constant").reshape(-1, len(st))
    pap = binary_closing(gaussian_filter1d(smp, 1.0, axis=1) > thr, structure=np.ones((1, 4)))
    d = np.diff(np.concatenate([np.zeros((len(p0), 1), bool), pap, np.zeros((len(p0), 1), bool)], 1).astype(np.int8), axis=1)
    return idx, st, d
def smooth(O):
    m = np.isfinite(O)
    med = median_filter(np.where(m, O, np.nanmedian(O)), 7)
    keep = m & (np.abs(O - med) <= 4)
    num = gaussian_filter(np.where(keep, O, 0), 2); den = gaussian_filter(keep.astype(float), 2)
    S_ = np.where(den > 0.15, num / np.maximum(den, 1e-6), np.nan)
    return S_, keep
def surface_from(P, n, mode):
    idx, st, d = runs(P, n, -4 if mode == "next" else -5, 45 if mode == "next" else 5)
    O = np.full(P.shape[:2], np.nan)
    for i in range(len(idx[0])):
        s0 = np.nonzero(d[i] == 1)[0]; s1 = np.nonzero(d[i] == -1)[0]
        th = (s1 - s0) * 0.5; ok = th >= 3; s0, s1 = s0[ok], s1[ok]
        if not len(s0): continue
        lo, hi = st[0] + s0 * 0.5, st[0] + (s1 - 1) * 0.5; cen = (lo + hi) / 2
        if mode == "next":
            cur = np.nonzero((lo <= 1.5) & (hi >= -1.5))[0]
            if len(cur): j = cur[0] + 1
            else: j = np.searchsorted(lo, 1.5)
            if j < len(cen): O[idx[0][i], idx[1][i]] = cen[j]
        else:
            j = np.argmin(np.abs(cen));
            if abs(cen[j]) <= 4: O[idx[0][i], idx[1][i]] = cen[j]
    Sm, keep = smooth(O)
    rough = np.abs(O - Sm)[keep]
    return P + Sm[..., None] * n, O, Sm, rough
sheets = []
n = normals(P)
Q, O, Sm, rough = surface_from(P, n, "snap")
say(f"sheet 0 (the seg snapped to its run centre): found {np.isfinite(O)[np.isfinite(P[..., 0])].mean():.1%}, offset p50 {np.nanmedian(Sm):+.1f}, roughness p50 {np.median(rough):.2f} p90 {np.percentile(rough, 90):.2f}")
sheets.append(Q)
for k in range(1, NL + 1):
    prev = sheets[-1]; n = normals(prev)
    Q, O, Sm, rough = surface_from(prev, n, "next")
    found = np.isfinite(O)[np.isfinite(prev[..., 0])].mean()
    n2 = normals(Q); Q2, O2, Sm2, rough2 = surface_from(Q, n2, "snap")
    say(f"sheet {k}: next run found at {found:.1%} of the nodes above; gap from sheet {k - 1} p10/p50/p90 {np.nanpercentile(Sm, 10):.1f} / {np.nanmedian(Sm):.1f} / {np.nanpercentile(Sm, 90):.1f} vox; "
        f"snap shift p50 {np.nanmedian(np.abs(Sm2)):.2f}; roughness p50 {np.median(rough2):.2f} p90 {np.percentile(rough2, 90):.2f}; surface on {np.isfinite(Q2[..., 0]).mean():.1%} of grid")
    sheets.append(Q2)
rep = {}
for k, Q in enumerate(sheets):
    od = f"{out}/sheet{k}"; os.makedirs(od, exist_ok=True)
    full = []
    for c in range(3):
        v = Q[..., c]; m = np.isfinite(v)
        z = zoom(np.nan_to_num(v, nan=0), S, order=1)[:X.shape[0], :X.shape[1]]; mz = zoom(m.astype(float), S, order=1)[:X.shape[0], :X.shape[1]] > 0.99
        full.append(np.where(mz & valid, z, -1).astype(np.float32))
    for c, arr in zip("zyx", full): tifffile.imwrite(f"{od}/{c}.tif", arr)
    json.dump({"format": "tifxyz", "scale": [1.0, 1.0], "type": "seg", "sheet": k, "source": "frag6trace.py: CT run centres traced sheet by sheet from the harness seg"}, open(f"{od}/meta.json", "w"))
    rep[k] = float((full[0] > 0).mean())
json.dump(rep, open(f"{out}/coverage.json", "w"))
from PIL import Image, ImageDraw, ImageFont
pal = [(255, 255, 255), (255, 160, 0), (255, 60, 60), (255, 0, 200), (80, 255, 80), (0, 230, 255), (255, 255, 0), (180, 120, 255), (120, 255, 180)]
for zc in (int(np.nanmedian(Z[valid])), int(np.nanpercentile(Z[valid], 25)), int(np.nanpercentile(Z[valid], 75))):
    sl = V[zc].astype(float); lo, hi = np.percentile(sl[sl > 0], [1, 99.5]); g = np.clip((sl - lo) / (hi - lo), 0, 1) * 220
    img = np.stack([g, g, g], -1)
    for k, Q in enumerate(sheets):
        m = np.isfinite(Q[..., 0]) & (np.abs(Q[..., 0] - zc) < 2)
        yy, xx = np.round(Q[m][:, 1]).astype(int), np.round(Q[m][:, 2]).astype(int); ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        img[yy[ok], xx[ok]] = pal[k % len(pal)]
    ys, xs = np.nonzero((np.abs(img[..., 0] - img[..., 1]) > 1) | (img == 255).all(-1))
    y0, y1 = max(ys.min() - 30, 0), min(ys.max() + 30, H); x0, x1 = max(xs.min() - 30, 0), min(xs.max() + 30, W)
    im = Image.fromarray(img[y0:y1, x0:x1].astype(np.uint8)); im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
    dr = ImageDraw.Draw(im); ft = ImageFont.load_default(size=22)
    dr.text((8, 6), f"frag6 z {zc}: traced sheets - 0 white (the harness seg, snapped), 1 orange, 2 red, 3 pink, 4 green, 5 cyan, 6 yellow", fill=(255, 255, 0), font=ft)
    im.save(f"{out}/xsec_z{zc}.png"); say(f"{out}/xsec_z{zc}.png")
