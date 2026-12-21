"""frag6layers.py SEGDIR VOL.u8 D H W OUTDIR: how many papyrus layers a fragment has around its labelled surface, and every layer as
a tifxyz on the seg's grid. VOL.u8: the whole volume, raw [D][H][W] (z y x). SEGDIR: tifxyz x/y/z.tif (voxel coordinates, -1 off).
At every 4th grid node: the unit normal (cross product of the grid's two tangents, oriented +y on average), the CT along it from -R..+R
(R 60 voxels, 0.5 steps), smoothed, papyrus = above the Otsu threshold of the fragment; layers = papyrus runs >= 3 voxels thick
(gaps < 2 voxels closed). The seg's own layer is the run containing offset 0 (or the nearest within 3 voxels); the others are
numbered -1, -2 .. (behind, along -n) and +1, +2 .. (in front). Each layer's offset (its run centre) is median-filtered over the
grid, upsampled to the full grid and written as OUTDIR/layer{k}/x,y,z.tif (-1 where that layer is absent). Prints the layer-count
histogram and the share of nodes that have each layer; writes cross-section PNGs."""
import sys, os, json, numpy as np, tifffile
from scipy.ndimage import map_coordinates, median_filter, gaussian_filter1d, zoom, binary_closing
a = sys.argv
seg, volf = a[1], a[2]; D, H, W = map(int, a[3:6]); out = a[6]; os.makedirs(out, exist_ok=True)
V = np.memmap(volf, np.uint8, "r", shape=(D, H, W))
X, Y, Z = [tifffile.imread(f"{seg}/{c}.tif").astype(np.float32) for c in "xyz"]
valid = X > 0
S = 4; R = int(os.environ.get('R', '60')); st = np.arange(-R, R + 0.25, 0.5)
gx, gy, gz = X[::S, ::S], Y[::S, ::S], Z[::S, ::S]; gv = valid[::S, ::S]
P = np.stack([gz, gy, gx], -1)   # z y x
du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
n = np.cross(du, dv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
ok = gv & np.isfinite(n).all(-1) & (np.linalg.norm(np.cross(du, dv), axis=-1) > 0.1)
okn = ok.copy(); okn[1:-1, 1:-1] &= gv[:-2, 1:-1] & gv[2:, 1:-1] & gv[1:-1, :-2] & gv[1:-1, 2:]
ok = okn
sgn = np.sign(np.nanmean(n[ok][:, 1])); n *= sgn
idx = np.nonzero(ok); p0 = P[idx]; nn = n[idx]
print(f"grid {X.shape}, nodes {ok.sum()} (every {S}), normal mean {nn.mean(0)}", flush=True)
smp = np.empty((len(p0), len(st)), np.float32)
B = 200000
for b in range(0, len(p0), B):
    q = p0[b:b + B, None, :] + st[None, :, None] * nn[b:b + B, None, :]
    smp[b:b + B] = map_coordinates(V, q.reshape(-1, 3).T, order=1, mode="constant", cval=0).reshape(-1, len(st))
smp = gaussian_filter1d(smp, 1.0, axis=1)
vals = np.asarray(V[::8, ::8, ::8]).ravel(); vals = vals[vals > 0]
hist, be = np.histogram(vals, 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
thr = c_[np.argmax((m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1))]
pap = smp > thr
pap = binary_closing(pap, structure=np.ones((1, 4)))   # close gaps < 2 voxels (4 samples)
print(f"Otsu {thr:.0f}; papyrus at offset 0: {pap[:, R * 2].mean():.1%}", flush=True)
KMAX = int(os.environ.get('KMAX', '6')); offs = np.full((len(p0), 2 * KMAX + 1), np.nan, np.float32); count = np.zeros(len(p0), int); seg_on = np.zeros(len(p0), bool)
d = np.diff(np.concatenate([np.zeros((len(p0), 1), bool), pap, np.zeros((len(p0), 1), bool)], 1).astype(np.int8), axis=1)
for i in range(len(p0)):
    s0 = np.nonzero(d[i] == 1)[0]; s1 = np.nonzero(d[i] == -1)[0]
    th = (s1 - s0) * 0.5; keep = th >= 3; s0, s1 = s0[keep], s1[keep]
    if not len(s0): continue
    cen = st[0] + (s0 + s1 - 1) / 2 * 0.5
    count[i] = len(cen)
    inside = (st[0] + s0 * 0.5 <= 3) & (st[0] + (s1 - 1) * 0.5 >= -3)
    if inside.any(): j0 = np.argmin(np.where(inside, np.abs(cen), 1e9)); seg_on[i] = True
    else: continue
    for j in range(len(cen)):
        k = j - j0
        if abs(k) <= KMAX: offs[i, k + KMAX] = cen[j]
print(f"nodes with the seg on papyrus (within 3 vox): {seg_on.mean():.1%}")
h = np.bincount(count[seg_on], minlength=8)
print("papyrus layers crossed along the normal within +-60 voxels (nodes on papyrus): " + ", ".join(f"{k}: {v / seg_on.sum():.1%}" for k, v in enumerate(h) if v))
rep = {"nodes": int(seg_on.sum()), "layers_hist": {int(k): int(v) for k, v in enumerate(h) if v}, "otsu": float(thr)}
G = np.full(gx.shape + (2 * KMAX + 1,), np.nan, np.float32); G[idx] = offs
for k in range(-KMAX, KMAX + 1):
    m = np.isfinite(G[..., k + KMAX]); share = m[ok].mean()
    rep[f"layer{k:+d}"] = float(share)
    if share < 0.02: continue
    o = G[..., k + KMAX].copy()
    med = median_filter(np.nan_to_num(o, nan=0), 5); cnt = median_filter(m.astype(np.float32), 5)
    o = np.where(m, o, np.where(cnt > 0.5, med, np.nan))
    print(f"layer {k:+d}: on {share:.1%} of nodes, offset p50 {np.nanmedian(o):+.1f} vox", flush=True)
    # upsample offsets + normals to the full grid
    fo = zoom(np.nan_to_num(o, nan=-999), S, order=0)[:X.shape[0], :X.shape[1]]
    fn = np.stack([zoom(n[..., c], S, order=1)[:X.shape[0], :X.shape[1]] for c in range(3)], -1)
    good = valid & (fo > -900)
    od = f"{out}/layer{k:+d}"; os.makedirs(od, exist_ok=True)
    for c, (arr, ax) in zip("xyz", ((X, 2), (Y, 1), (Z, 0))):
        v = np.where(good, arr + fo * fn[..., ax], -1).astype(np.float32); tifffile.imwrite(f"{od}/{c}.tif", v)
    json.dump({"format": "tifxyz", "scale": [1.0, 1.0], "type": "seg", "layer": k, "source": "frag6layers.py CT ridges along the seg normals"}, open(f"{od}/meta.json", "w"))
json.dump(rep, open(f"{out}/report.json", "w"), indent=1)
# cross-sections: a z slice through the middle of the seg, CT + the seg (white) + every layer's points coloured
from PIL import Image, ImageDraw, ImageFont
pal = {0: (255, 255, 255), -1: (0, 200, 255), 1: (255, 160, 0), -2: (60, 120, 255), 2: (255, 60, 60), -3: (160, 80, 255), 3: (255, 0, 200), 4: (80, 255, 80), 5: (0, 255, 255), 6: (255, 255, 0), 7: (180, 120, 60), 8: (120, 255, 180)}
for zc in (int(np.nanmedian(Z[valid])),):
    sl = np.asarray(V[zc]).astype(float); lo, hi = np.percentile(sl[sl > 0], [1, 99.5]); g = np.clip((sl - lo) / (hi - lo), 0, 1) * 220
    img = np.stack([g, g, g], -1)
    near = np.abs(gz - zc) < 1.0
    for k in range(-3, 9):
        m = near & np.isfinite(G[..., k + KMAX])
        if not m.any(): continue
        q = np.stack([gz[m], gy[m], gx[m]], -1) + G[..., k + KMAX][m][:, None] * n[m]
        yy, xx = np.round(q[:, 1]).astype(int), np.round(q[:, 2]).astype(int)
        okp = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1): img[np.clip(yy[okp] + dy, 0, H - 1), np.clip(xx[okp] + dx, 0, W - 1)] = pal[k]
    im = Image.fromarray(img.astype(np.uint8)); dr = ImageDraw.Draw(im); ft = ImageFont.load_default(size=18)
    dr.text((6, 4), f"frag6 vol9 z {zc}: harness seg = layer 0 (white); layers behind -1 cyan, -2 blue, -3 violet; deeper +1 orange, +2 red, +3 pink, +4 green, +5 cyan, +6 yellow, +7 brown, +8 mint", fill=(255, 255, 0), font=ft)
    im.save(f"{out}/xsec_z{zc}.png"); print(f"{out}/xsec_z{zc}.png")
    ys, xs = np.nonzero((img[..., 0] != img[..., 1]) | (img[..., 2] != img[..., 1]) | ((img == 255).all(-1)))
    ys, xs = ys[ys > 30], xs[ys > 30]
    if len(ys):
        y0, y1, x0, x1 = max(ys.min() - 40, 0), min(ys.max() + 40, H), max(xs.min() - 40, 0), min(xs.max() + 40, W)
        cx = (x0 + x1) // 2; x0, x1 = max(cx - 450, 0), min(cx + 450, W)
        crop = im.crop((x0, y0, x1, y1)); crop = crop.resize((crop.width * 2, crop.height * 2), Image.NEAREST); crop.save(f"{out}/xsec_z{zc}_zoom.png"); print(f"{out}/xsec_z{zc}_zoom.png")
