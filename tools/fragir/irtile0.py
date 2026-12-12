"""fragir/irtile0.py FRAGDIR [N] [T]: the published IR's fit to the CT at full resolution (3.24 um), on N x N tiles (default 3) of T canvas
px (default 1024, 3.3 mm) spread over a canvas fragment (fetched by tools/fragfetchir.py: result.ppm is in level-0 voxels, which are
canvas px). Per tile: fetches only the level-0 CT chunks under its surface points into FRAGDIR/vol0tiles.zarr (kept, reused), renders
the CT face (mean over t = -3..0 voxels along the normal) on the canvas, and finds the shift of the IR (band-passed, both polarities)
by NCC over +-IRT0_SEARCH px (default 96, 311 um), band pass IRT0_LO..IRT0_HI px (default 4..40). Reports per tile: the shift (um), its NCC and the margin over the best peak 12+ px away (a distinct peak
has margin >= 0.03); writes FRAGDIR/irtile0.json and irtile0_K.png (CT face | IR, the tile)."""
import json, os, subprocess, sys
import numpy as np, zarr, scipy.fft as sf
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3; T = int(sys.argv[3]) if len(sys.argv) > 3 else 1024; S = int(os.environ.get('IRT0_SEARCH', 96)); B0, B1 = float(os.environ.get('IRT0_LO', 4)), float(os.environ.get('IRT0_HI', 40))
FJ = json.load(open(D + "/fetch.json")); BASE = f'{FJ["volpkg"]}/{FJ["zarr"]}/0'
with open(D + "/result.ppm", "rb") as f:
    hdr = {}
    while True:
        ln = f.readline().decode().strip()
        if ln == "<>": break
        k, v = ln.split(":", 1); hdr[k.strip()] = v.strip()
    W, H, dim = int(hdr["width"]), int(hdr["height"]), int(hdr["dim"])
    ppm = np.memmap(f, np.float64, "r", offset=f.tell(), shape=(H, W, dim))
ir = np.array(Image.open(D + "/ir.png").convert("L"), np.float32)
mk = np.array(Image.open(D + "/mask.png").convert("L")) > 127
Z = D + "/vol0tiles.zarr"; os.makedirs(Z, exist_ok=True)
if not os.path.exists(Z + "/.zarray"): subprocess.run(["curl", "-sfL", "--retry", "3", "-o", Z + "/.zarray", BASE + "/.zarray"], check=True)
za = json.load(open(Z + "/.zarray")); ch = np.array(za["chunks"]); shp = np.array(za["shape"])
def bp(a, m):   # band pass B0 .. B1 px inside the mask (the published IR is softer than the 3.24 um CT)
    w = m.astype(np.float32); g = lambda s: gaussian_filter(a * w, s) / np.maximum(gaussian_filter(w, s), 1e-3)
    return (g(B0) - g(B1)) * m
def ncc(I, t):   # valid-mode NCC of template t in I
    F = lambda a: sf.rfft2(a, I.shape); t = t - t.mean(); n = t.size; o = np.ones_like(t)
    num = sf.irfft2(F(I) * np.conj(F(t)), I.shape); s1 = sf.irfft2(F(I) * np.conj(F(o)), I.shape); s2 = sf.irfft2(F(I * I) * np.conj(F(o)), I.shape)
    c = num / np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-6) * (t * t).sum() + 1e-9)
    return c[:I.shape[0] - t.shape[0] + 1, :I.shape[1] - t.shape[1] + 1]
# tile centres: an N x N grid over the mask's bounding box, each moved to the tile with the most mask nearby
ys, xs = np.nonzero(mk[::16, ::16]); y0, y1, x0, x1 = ys.min() * 16, ys.max() * 16, xs.min() * 16, xs.max() * 16
res = []
for a in range(N):
    for b in range(N):
        cy = int(y0 + (a + 0.5) * (y1 - y0) / N) - T // 2; cx = int(x0 + (b + 0.5) * (x1 - x0) / N) - T // 2
        cy = int(np.clip(cy, S, H - T - S)); cx = int(np.clip(cx, S, W - T - S))
        if mk[cy:cy + T, cx:cx + T].mean() < 0.7: continue
        P = np.asarray(ppm[cy - S:cy + T + S, cx - S:cx + T + S])
        ok = P[..., 0] != 0
        if ok[S:-S, S:-S].mean() < 0.7: continue
        xyz = P[ok][:, :3]; n_ = P[ok][:, 3:6]
        zyx = xyz[:, ::-1]; lo = np.maximum(np.floor(zyx.min(0)).astype(int) - 6, 0); hi = np.minimum(np.ceil(zyx.max(0)).astype(int) + 7, shp)
        keys = [(i, j, k) for i in range(lo[0] // ch[0], (hi[0] - 1) // ch[0] + 1) for j in range(lo[1] // ch[1], (hi[1] - 1) // ch[1] + 1)
                for k in range(lo[2] // ch[2], (hi[2] - 1) // ch[2] + 1)]
        todo = [k for k in keys if not os.path.exists(f"{Z}/{k[0]}/{k[1]}/{k[2]}")]
        for k in todo: os.makedirs(f"{Z}/{k[0]}/{k[1]}", exist_ok=True)
        xa = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sfL --retry 3 -o "{Z}/{{}}.part" "{BASE}/{{}}" && mv "{Z}/{{}}.part" "{Z}/{{}}" || rm -f "{Z}/{{}}.part"'],
                              stdin=subprocess.PIPE, text=True)
        xa.communicate("\n".join(f"{i}/{j}/{k}" for i, j, k in todo))
        V = np.asarray(zarr.open(Z, mode="r")[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
        nz = n_[:, ::-1]; f = np.zeros(len(zyx), np.float32)
        for t in (-3, -2, -1, 0): f += map_coordinates(V, (zyx + t * nz - lo).T, order=1, mode="nearest") / 4
        face = np.zeros(ok.shape, np.float32); face[ok] = f
        m = ok & mk[cy - S:cy + T + S, cx - S:cx + T + S]
        Fb = bp(face, m); best = None
        for sgn in (1, -1):
            Ib = bp(sgn * ir[cy:cy + T, cx:cx + T], mk[cy:cy + T, cx:cx + T])
            c = ncc(Fb, Ib); i = np.unravel_index(c.argmax(), c.shape); pk = float(c[i])
            c2 = c.copy(); c2[max(i[0] - 12, 0):i[0] + 13, max(i[1] - 12, 0):i[1] + 13] = -1
            r = {"tile": [cy, cx], "polarity": sgn, "shift_um": [round((i[0] - S) * 3.24, 1), round((i[1] - S) * 3.24, 1)],
                 "ncc": round(pk, 3), "margin": round(pk - float(c2.max()), 3), "ncc_at_0": round(float(c[S, S]), 3), "chunks": len(keys)}
            if best is None or r["ncc"] > best["ncc"]: best = r
        res.append(best); print(json.dumps(best), flush=True)
        n8 = lambda x, mm: (np.clip((x - np.percentile(x[mm], 1)) / max(np.percentile(x[mm], 99) - np.percentile(x[mm], 1), 1e-6), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(np.concatenate([n8(face[S:-S, S:-S], m[S:-S, S:-S]), n8(ir[cy:cy + T, cx:cx + T], mk[cy:cy + T, cx:cx + T])], 1)).save(f"{D}/irtile0_{len(res) - 1}.png")
dist = [np.hypot(*r["shift_um"]) for r in res if r["margin"] >= 0.03]
out = {"tiles": res, "distinct": len(dist), "shift_um_median": round(float(np.median(dist)), 1) if dist else None}
json.dump(out, open(D + "/irtile0.json", "w"), indent=1)
print(f"{D}: {len(res)} tiles, {len(dist)} with a distinct peak; shift |d| median {out['shift_um_median']} um")
