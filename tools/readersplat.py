"""readersplat.py SEGDIRS OUT --scroll S --scan ID [--boxes K] [--box E] [--weight W] [--jobs J]: 2D reader maps of published 9 um segments lifted to
3D training items (mega ft's irt encoding) on the native scan, nothing degraded.
SEGDIRS: comma-separated dirs, each x.tif y.tif z.tif meta.json (tifxyz, level-0 voxels) and r3.tif r4.tif (reader-v3 / v4, u8, the mesh's
grid at 1/scale). All segments of one scan are pooled: a box may hold several sheets. K boxes of E^3 (default 320), greedy by min(ink, not ink):
a box is under 3 mm, so by ink alone it sits inside one stroke.
Teacher rule, per map pixel, p = the mean of the two readers (light 3 px blur of each): INK both > 0.45, soft target p rescaled to 0.75..1;
NOT INK both < 0.30 and within 160 px of ink (text the readers can read; a page they are blind on says nothing), at least 6 px from ink;
the rest, disagreement included, no target.
Depth: the sheet's CT profile along the normal (smoothed over the sheet) gives its peak and the half-way fall toward the umbilicus, the inner
face; targets go -2..0 voxels from it (ink: soft p; not ink: also the sheet's body down to the peak - 1). AIR: voxels on the normals of
labelled pixels (-10..+10) whose lightly smoothed CT is under the gap level (peak and gap midpoint less a quarter): not ink, cracks included,
and they win over ink. A pixel whose
face lies over 5.5 voxels from the traced sheet, or 1.5 off its neighbourhood's, or on a sheet of low contrast, gets no target. Boxes pass build/reserved (reserved thirds and the dev set, 256 voxels) before any CT is read, and stay clear of --avoid.
-> OUT-bK/{vol9.zarr, irtarget.zarr, prep.json}, one items line each; a depth check: CT and ink / no-ink contrast by depth from the face."""
import json, multiprocessing as mp, os, subprocess, sys, time, urllib.request, concurrent.futures as cf
import numpy as np, tifffile, zarr, numcodecs
from numcodecs import Blosc
from scipy import ndimage as ni
a = sys.argv; arg = lambda k, d: a[a.index(k) + 1] if k in a else d
SEG, OUT, S, SCAN = a[1].split(","), a[2], arg("--scroll", ""), arg("--scan", "")
DU = "--dark-unknown" in a   # sheet the readers left dark: no target, not "no ink" (on an unseen wrap they miss about a third of the strokes); air stays no ink
K, E, WT = int(arg("--boxes", 12)), int(arg("--box", 320)), arg("--weight", "1"); AV = [list(map(int, b.split(":"))) for b in arg("--avoid", "").split(",") if b]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
row = [l.rstrip("\n").split("\t") for l in open(ROOT + "/data/sslsources.tsv") if l.startswith(f"{S}-{SCAN}\t")][0]; assert row[4] == "0"
URL, shp = row[6] + "/0", None
za = json.loads(urllib.request.urlopen(URL + "/.zarray", timeout=60).read()); shp = np.array(za["shape"]); assert za["chunks"] == [128] * 3
cod = numcodecs.get_codec(za["compressor"]) if za.get("compressor") else None; cen = shp[1:] / 2
def chunk(c):
    for t in range(6):
        try:
            b = urllib.request.urlopen(f"{URL}/{c[0]}/{c[1]}/{c[2]}", timeout=120).read()
            return np.frombuffer(cod.decode(b) if cod else b, np.uint8).reshape(128, 128, 128)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return np.zeros((128,) * 3, np.uint8)
        except Exception: pass
        time.sleep(2 * t + 1)
    raise SystemExit(f"chunk {c} failed")
G = []
for d in SEG:
    V = np.stack([tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "zyx"]); ok = (V > 0).all(0); k = round(1 / json.load(open(d + "/meta.json"))["scale"][0])
    r = [tifffile.imread(f"{d}/{c}.tif") for c in ("r3", "r4")]; r = [ni.gaussian_filter((q if q.ndim == 2 else q[..., 0]).astype(np.float32) / 255, 1.2) for q in r]
    H, W = min(r[0].shape[0], (V.shape[1] - 1) * k), min(r[0].shape[1], (V.shape[2] - 1) * k); r = [q[:H, :W] for q in r]
    gy, gx = np.meshgrid(np.arange(H) / k, np.arange(W) / k, indexing="ij"); i, j = gy.astype(int), gx.astype(int); m = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]
    fy, fx = (gy - i).astype(np.float32), (gx - j).astype(np.float32); P = np.stack([c[i, j] * (1 - fy) * (1 - fx) + c[i + 1, j] * fy * (1 - fx) + c[i, j + 1] * (1 - fy) * fx + c[i + 1, j + 1] * fy * fx for c in V])
    w = np.maximum(ni.gaussian_filter(m.astype(np.float32), 6), 1e-3); Q = np.stack([ni.gaussian_filter(np.where(m, c, 0), 6) / w for c in P])
    n = np.cross(np.gradient(Q, axis=1), np.gradient(Q, axis=2), axis=0); n /= np.maximum(np.linalg.norm(n, axis=0), 1e-6)
    t = ((cen[0] - P[1]) * n[1] + (cen[1] - P[2]) * n[2])[m]; s = 1.0 if np.median(t) > 0 else -1.0; n *= s
    in_ = ni.binary_erosion(m, iterations=16); ink = (r[0] > .45) & (r[1] > .45) & in_; ink = ni.binary_opening(ink, iterations=1)
    lab, nl = ni.label(ink); sz = np.bincount(lab.ravel()); sz[0] = 0; ink = sz[lab] >= 60
    dt = ni.distance_transform_edt(~ink); neg = in_ & (r[0] < .30) & (r[1] < .30) & (dt > 6) & (dt < 160)
    L = np.where(ink, np.clip(.75 + .25 * ((r[0] + r[1]) / 2 - .45) / .4, .75, 1), np.where(neg, 0, -1)).astype(np.float32)
    G.append((d, P, n, m, L)); print(f"{os.path.basename(d)}: {m.sum()} px, ink {ink.sum()}, not ink {neg.sum()}, no target {(m & (L < 0)).sum()}; normal toward the axis on {np.mean(t * s > 0):.2f}", flush=True)
pts = np.concatenate([np.concatenate([P[:, ::4, ::4][:, L[::4, ::4] >= 0], L[::4, ::4][L[::4, ::4] >= 0][None]]) for _, P, n, m, L in G], 1)
used = np.zeros(pts.shape[1], bool); bad = []; B = []
while len(B) < K:
    q = ~used; c = (pts[:3] // (E // 2)).astype(int); best = (0, None)
    u, iv = np.unique(c[:, q], axis=1, return_inverse=True); D = dict(zip(map(tuple, u.T), np.stack([np.bincount(iv.ravel(), (pts[3][q] > 0) == z) for z in (0, 1)], 1)))
    for t in D:
        o = tuple(int(x) * (E // 2) for x in t)
        if o in bad: continue
        v = min(sum(D.get((t[0] + e, t[1] + f, t[2] + g), np.zeros(2)) for e in (0, 1) for f in (0, 1) for g in (0, 1)))
        if v > best[0]: best = (v, o)
    if best[1] is None or best[0] < 400: break
    o = np.array(best[1]); hi = np.minimum(o + E, shp); bad.append(best[1])
    if any(np.all(o < np.array(v[3:]) + 64) and np.all(hi > np.array(v[:3]) - 64) for v in AV): continue
    x = subprocess.run([ROOT + "/build/reserved", "-l", OUT + "-boxes.log", "-"], input=f"{S} {SCAN} " + " ".join(map(str, [*o, *hi])) + "\n", capture_output=True, text=True, cwd=ROOT)
    if x.returncode: print("refused:", x.stdout.strip()[:140], flush=True); continue
    B.append((o, hi)); used |= np.all((pts[:3] >= o[:, None]) & (pts[:3] < hi[:, None]), 0)
print(f"{len(B)} boxes hold {used.mean():.2f} of the labelled points, {(used & (pts[3] > 0)).sum() / max((pts[3] > 0).sum(), 1):.2f} of the ink", flush=True)
D = np.arange(-12, 12.01, .5, np.float32); comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
def cut(b):
    o, hi = B[b]
    c0, c1 = o // 128, (hi - 1) // 128 + 1; ks = [(z, y, x) for z in range(c0[0], c1[0]) for y in range(c0[1], c1[1]) for x in range(c0[2], c1[2])]; A = np.zeros((c1 - c0) * 128, np.uint8)
    with cf.ThreadPoolExecutor(12) as ex:
        for q, v in zip(ks, ex.map(chunk, ks)): z = (np.array(q) - c0) * 128; A[z[0]:z[0] + 128, z[1]:z[1] + 128, z[2]:z[2] + 128] = v
    v = A[tuple(slice(p, q) for p, q in zip(o - c0 * 128, hi - c0 * 128))].copy(); del A; sh = np.array(v.shape); sm = ni.gaussian_filter(v.astype(np.float32), .7)
    T = np.zeros(v.shape, np.float32); C = np.zeros(v.shape, np.uint16); NG = np.zeros(v.shape, bool); AIR = np.zeros(v.shape, bool); prof = [np.zeros((3, 25)) for _ in range(2)]; used_seg = []
    for d, P, n, m, L in G:
        ib = m & np.all((P >= o[:, None, None] + 13) & (P < hi[:, None, None] - 13), 0); lb = ib & (L >= 0)
        if lb.sum() < 2000: continue
        ys, xs = np.where(ib); w_ = (slice(max(ys.min() - 4, 0), ys.max() + 5), slice(max(xs.min() - 4, 0), xs.max() + 5)); P, n, ib, lb, L = P[(slice(None), *w_)] - o[:, None, None], n[(slice(None), *w_)], ib[w_], lb[w_], L[w_]
        ct = np.zeros((len(D), *ib.shape), np.float32)
        for t, dd in enumerate(D): ct[t][ib] = ni.map_coordinates(v, (P + n * dd)[:, ib], order=1)
        w = np.maximum(ni.gaussian_filter(ib.astype(np.float32), 5), 1e-3); F = np.stack([ni.gaussian_filter(q, 5) / w for q in ct]); ix = np.arange(len(D))[:, None, None]
        pk = np.argmax(np.where((np.abs(D) <= 5)[:, None, None], F, -1), 0); top = np.take_along_axis(F, pk[None], 0)[0]; aft = (ix >= pk[None]) & (ix <= pk[None] + 14); low = np.where(aft, F, 999).min(0)
        half = aft & (F <= ((top + low) / 2)[None]); rec = np.where(half.any(0), D[np.argmax(half, 0)], D[pk] + 3); rec = ni.median_filter(rec, 25).astype(np.float32); cr = top - low
        lb &= (cr > 20) & (rec > D[pk]) & (rec > -2) & (rec < 5.5) & (np.abs(rec - ni.uniform_filter(rec, 61)) < 1.5); gap = (top + low) / 2 - .25 * cr; used_seg.append([os.path.basename(d), int(lb.sum()), int((lb & (L > 0)).sum()), round(float(np.median(rec[lb])) if lb.any() else 0, 2), round(float(np.median(cr[ib])), 1)])
        for t, e in enumerate(range(-6, 7)):
            q = np.clip(np.rint((rec + e + 12) * 2).astype(int), 0, len(D) - 1); g = np.take_along_axis(ct, q[None], 0)[0]
            for z, ms in enumerate((lb & (L == 0), lb & (L > 0))): prof[z][:, t] += ms.sum(), g[ms].sum(), (g[ms] ** 2).sum()
        X, N, R, LL, PK, GP = P[:, lb], n[:, lb], rec[lb], L[lb], D[pk][lb], gap[lb]
        def put(off, sel): g = np.rint(X[:, sel] + N[:, sel] * off).astype(int); k_ = np.all((g >= 0) & (g < sh[:, None]), 0); return g[:, k_], k_
        for e in np.arange(-2, .01, .5):
            s_ = LL > 0; g, k_ = put((R + e)[s_], s_); np.add.at(T, tuple(g), LL[s_][k_]); np.add.at(C, tuple(g), 1)
        s_ = LL == 0
        for e in np.arange(-6, .51, .5): z = s_ & ((R + e >= PK - 1) | (e >= -2)); g, k_ = put((R + e)[z], z); NG[tuple(g)] = True
        for e in np.arange(-10, 10.01, .5): g, k_ = put(np.full(X.shape[1], e, np.float32), slice(None)); AIR[tuple(g)] |= sm[tuple(g)] < GP[k_]
    t = np.where(C > 0, 1 + np.rint(254 * T / np.maximum(C, 1)), np.where(NG & (not DU), 1, 0)).astype(np.uint8); t[AIR] = 1
    od = f"{OUT}-b{b}"; os.makedirs(od, exist_ok=True)
    for nm, r in (("vol9.zarr", v), ("irtarget.zarr", t)): z = zarr.open(f"{od}/{nm}", mode="w", shape=tuple(map(int, sh)), chunks=(128,) * 3, dtype="u1", compressor=comp, zarr_format=2); z[:] = r
    f = lambda q: (q[1] / np.maximum(q[0], 1), np.sqrt(np.maximum(q[2] / np.maximum(q[0], 1) - (q[1] / np.maximum(q[0], 1)) ** 2, 1e-6))); (m0, s0), (m1, _) = f(prof[0]), f(prof[1]); con = ((m1 - m0) / s0)[:13].round(2).tolist()
    json.dump({"scroll": S, "scan": SCAN, "box_level0": [o.tolist(), hi.tolist()], "segments": used_seg, "ink_vox": int((t > 1).sum()), "neg_vox": int((t == 1).sum()), "air_vox": int(AIR.sum()), "ct_profile": m0[:13].round(1).tolist(), "ct_contrast_by_depth": con}, open(od + "/prep.json", "w"), indent=1)
    print(f"  b{b} {o.tolist()} segments {len(used_seg)}, ink {(t > 1).sum()} not ink {(t == 1).sum()} (air {AIR.sum()}); contrast at -6..+6 {con}", flush=True)
    print(f"{os.path.basename(OUT)}-b{b}\t{od}/vol9.zarr\t{od}/irtarget.zarr\t-\t{WT}\tirt\tscroll:{S},labels:reader-v34,reserved-checked", flush=True)
with mp.get_context("fork").Pool(int(arg("--jobs", 1))) as pool: pool.map(cut, range(len(B)), chunksize=1)
print("READERSPLAT DONE", flush=True)
