"""p4prep.py LABELS OUT MODEL.json [--boxes K] [--edge E]: the Paris 4 held-out band of mega's validation harness.

Band: z [50000, 55000) of the ESRF 2.4 um scan 20260411134726 (the training sampler keeps 500 voxels clear of it). From the 8 labelled
segments (LABELS = .../ink-segments/PHercParis4: mesh/*-on-20260411134726-2.4um.tifxyz, ink-labels/*/*/{inklabels,supervision}.zarr)
it takes the supervised surface points inside the band on the label pyramid's level 2 (4 label pixels, ~9.6 um; the mesh, stored
every 20 label pixels, upsampled bilinearly by 5), with normals from the mesh. It picks K (default 4) boxes of E^3 (default 1280)
2.4 um voxels holding the most supervised ink points, fetches their S3 chunks, and downscales each to 9.362 um with the M1 model
(tools/degrade.py): OUT/bK/vol9.zarr, surf.npz, prep.json in tools/fragprep.py's format, so tools/fragscore.py scores them."""
import glob, json, os, subprocess, sys
import numpy as np, tifffile, zarr
from numcodecs import Blosc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade

L, OUT, MODEL = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
K, E = 4, 1280
for i, a in enumerate(sys.argv):
    if a == "--boxes": K = int(sys.argv[i + 1])
    if a == "--edge": E = int(sys.argv[i + 1])
Z0, Z1, UM = 50000, 55000, 2.4
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0"

def up5(a):   # bilinear x5 (corner-aligned nodes every 5 output pixels)
    h, w = a.shape; yi = np.arange(h * 5) / 5; xi = np.arange(w * 5) / 5
    y0 = np.minimum(yi.astype(int), h - 2); x0 = np.minimum(xi.astype(int), w - 2); fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    return (a[y0][:, x0] * (1 - fy) * (1 - fx) + a[y0 + 1][:, x0] * fy * (1 - fx) + a[y0][:, x0 + 1] * (1 - fy) * fx + a[y0 + 1][:, x0 + 1] * fy * fx)

P, N, I = [], [], []
for seg in sorted(glob.glob(L + "/*/")):
    m = glob.glob(seg + "mesh/*-on-20260411134726-2.4um.tifxyz")
    if not m: continue
    X, Y, Zm = (tifffile.imread(f"{m[0]}/{c}.tif").astype(np.float32) for c in "xyz")
    ok0 = (Zm > 0) & np.isfinite(Zm)
    # rows of the coarse grid touching the band (+-1 row margin)
    rows = np.where(np.any(ok0 & (Zm >= Z0 - 200) & (Zm < Z1 + 200), 1))[0]
    if not len(rows): continue
    r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, Zm.shape[0])
    X, Y, Zm, ok0 = X[r0:r1], Y[r0:r1], Zm[r0:r1], ok0[r0:r1]
    lab = glob.glob(seg + "ink-labels/*/*/")[0]
    ink = zarr.open(lab + "inklabels.zarr", mode="r")["2"][r0 * 5:r1 * 5]
    sup = zarr.open(lab + "supervision.zarr", mode="r")["2"][r0 * 5:r1 * 5]
    x, y, z = up5(X), up5(Y), up5(Zm); okm = up5(ok0.astype(np.float32)) > 0.999
    h, w = min(x.shape[0], ink.shape[0]), min(x.shape[1], ink.shape[1])
    x, y, z, okm, ink, sup = x[:h, :w], y[:h, :w], z[:h, :w], okm[:h, :w], ink[:h, :w], sup[:h, :w]
    pos = np.stack([z, y, x], -1)
    du = np.gradient(pos, axis=1); dv = np.gradient(pos, axis=0)
    nr = np.cross(du, dv); nr /= np.maximum(np.linalg.norm(nr, axis=-1, keepdims=True), 1e-9)
    sel = okm & (sup > 127) & (z >= Z0) & (z < Z1)
    P.append(pos[sel]); N.append(nr[sel]); I.append(ink[sel] > 127)
    print(f"{os.path.basename(seg[:-1])}: {sel.sum()} supervised points in the band, ink {I[-1].mean():.3f}")
P, N, I = np.concatenate(P), np.concatenate(N), np.concatenate(I)
# boxes: greedy over a grid of E/2 steps, most ink points, not overlapping
lo = np.floor(P.min(0)).astype(int)
cell = np.floor((P - lo) / (E // 2)).astype(int)
boxes = []
used = np.zeros(len(P), bool)
for _ in range(K):
    best, bc = -1, None
    for c in np.unique(cell[I & ~used], axis=0):
        o = lo + c * (E // 2)
        inb = np.all((P >= o + 32) & (P < o + E - 32), 1) & ~used
        s = (inb & I).sum()
        if s > best: best, bc = s, o
    if bc is None or best <= 0: break
    inb = np.all((P >= bc + 32) & (P < bc + E - 32), 1) & ~used
    boxes.append((bc, inb)); used |= np.all((P >= bc) & (P < bc + E), 1)
def fetch_box(url, d, o, e, c=128):
    """the 128^3 chunks of a zarr v2 ('/' keys) that box o + [0, e)^3 touches, to d (parallel curl; missing chunks stay fill)"""
    import urllib.request
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(d + "/.zarray"): open(d + "/.zarray", "wb").write(urllib.request.urlopen(url + "/.zarray").read())
    ks = [f"{a}/{b}/{c_}" for a in range(o[0] // c, (o[0] + e - 1) // c + 1) for b in range(o[1] // c, (o[1] + e - 1) // c + 1)
          for c_ in range(o[2] // c, (o[2] + e - 1) // c + 1)]
    todo = [k for k in ks if not os.path.exists(f"{d}/{k}")]
    for k in todo: os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf -o "{d}/{{}}" "{url}/{{}}" || rm -f "{d}/{{}}"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))

s = 9.362 / UM
for k, (o, inb) in enumerate(boxes):
    d = f"{OUT}/b{k}"; os.makedirs(d + "/src", exist_ok=True)
    fetch_box(URL, d + "/src/ct.zarr", o, E)
    v = zarr.open(d + "/src/ct.zarr", mode="r")[o[0]:o[0] + E, o[1]:o[1] + E, o[2]:o[2] + E]
    v9 = degrade.downscale(v, UM, MODEL, np.random.default_rng(k))
    zo = zarr.open(d + "/vol9.zarr", mode="w", shape=v9.shape, chunks=(128, 128, 128), dtype="u1",
                   compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
    zo[:] = v9
    # points in vol9 voxels: voxel c of vol9 is centred at 2.4 um position c * s + (s - 1) / 2 of the box
    p9 = (P[inb] - o - (s - 1) / 2) / s
    ij = np.stack([np.arange(inb.sum()), np.zeros(inb.sum(), int)], 1)
    np.savez_compressed(d + "/surf.npz", pos=p9.astype(np.float32), nrm=N[inb].astype(np.float32), ink=I[inb].astype(np.uint8),
                        ij=ij.astype(np.int32), shape=np.array([inb.sum(), 1], np.int32))
    json.dump({"box_zyx_2p4um": [int(t) for t in o], "edge": E, "shape9": list(v9.shape), "points": int(inb.sum()), "ink_points": int(I[inb].sum()),
               "band_z_2p4um": [Z0, Z1]}, open(d + "/prep.json", "w"), indent=1)
    print(f"b{k} at {o.tolist()}: {inb.sum()} points, ink {I[inb].mean():.3f}, vol9 {v9.shape}")
    with open(f"{OUT}/boxes.txt", "a") as f:
        f.write(f"PHercParis4 20260411134726 {o[0]} {o[1]} {o[2]} {o[0] + E} {o[1] + E} {o[2] + E}\n")
