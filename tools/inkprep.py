"""inkprep.py LABELS OUT [--n N] [--side S] [--shell R] [--seed S] [--reserved BIN] [--table TSV]: training items of nwc's inkpaint
(examples/inkpaint.c: 2.4 um ink inpainting) from PHercParis4's labelled segments.

LABELS = .../ink-segments/PHercParis4: per segment mesh/*-on-20260411134726-2.4um.tifxyz (a grid every 20 label pixels; volume x y z
at 2.4 um) and ink-labels/*/*/{inklabels,supervision}.zarr (level 0: one pixel per 2.4 um of surface). Per segment N boxes of S^3
voxels of the ESRF 2.4 um scan 20260411134726, centred on supervised label points (half ink, half no-ink), drawn deterministically
(--seed), every box kept 500 voxels clear of mega's p4h validation band (z 50000-55000) and checked with build/reserved -l before
any chunk of it is read (the log: OUT/reserved.log).

Recto side: the normal is turned toward the scroll's umbilicus (the published one, its x y at the point's z): the papyrus was rolled
writing in, and Paris 4's ink sits on that face, ~10 voxels at 2.4 um out from the label surface at all of p4h's points (aab4).
An item (zstd; inkpaint.c's format, 10 u8 planes of S^3): the CT; the shell M (|d - O| <= R voxels, d the distance from the segment's
surface along the umbilicus-ward normal, O --ink-off, default 10); phase cos / sin 127 (none yet: WSM v2's phase comes later); d
(128 + 4 d, 255 farther than 24 voxels); the unit normal ((n + 1) 127.5); ink known / probability inside the shell: the human label where supervised, else
ink_3d_dino_guided v3-78k's published map (labels:dg-pseudo). Out: OUT/ip-SEG-K.zst + .json (the box, the centre, the sources), and on
stdout one line an item: PATH, then its sources (scroll:PHercParis4,labels:vc-ink-human,labels:dg-pseudo,reserved-checked)."""
import argparse, glob, json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, tifffile, zarr
from numcodecs import Blosc

ap = argparse.ArgumentParser()
ap.add_argument("labels"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=40); ap.add_argument("--side", type=int, default=96); ap.add_argument("--shell", type=float, default=8)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--reserved", default="/data/mega/mega-src/build/reserved")
ap.add_argument("--ink-off", type=float, default=10)
ap.add_argument("--umb", default="/data/mega/syn/umbP4.json")
ap.add_argument("--table", default="/data/mega/mega-src/data/reserved.tsv"); ap.add_argument("--segs", default="")
A = ap.parse_args()
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4"
CT = S3 + "/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0"          # 128^3 raw chunks
DG = S3 + "/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/0"   # 256^3 blosc chunks
SCAN, SHAPE = "20260411134726", (75784, 32693, 32693)
BAND = (50000 - 500, 55000 + 500)
STYLE = 1   # inkpaint style rows: 0 unknown, 1 PHercParis4, 2 PHerc1667
RFAR = 24.0
_u = json.load(open(A.umb))["control_points"]
UMB = np.array(sorted((c["z"], c["y"], c["x"]) for c in _u), np.float64)   # (z y x, by z)


def umb_yx(z):
    return np.stack([np.interp(z, UMB[:, 0], UMB[:, 1]), np.interp(z, UMB[:, 0], UMB[:, 2])], -1)
os.makedirs(A.out, exist_ok=True)
LOG = os.path.join(A.out, "reserved.log")
SRC = "scroll:PHercParis4,labels:vc-ink-human,labels:dg-pseudo,reserved-checked"


def fetch(u):
    for _ in range(5):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
    raise RuntimeError("cannot fetch " + u)


def read_box(base, c, z0, y0, x0, n, blosc):
    """a box [z0, z0 + n)^3 of a zarr v2 u8 array with '/'-separated chunks of c^3 (absent chunks: 0)"""
    out = np.zeros((n, n, n), np.uint8); codec = Blosc() if blosc else None
    keys = [(a, b, d) for a in range(z0 // c, (z0 + n - 1) // c + 1) for b in range(y0 // c, (y0 + n - 1) // c + 1) for d in range(x0 // c, (x0 + n - 1) // c + 1)]
    def one(k):
        r = fetch(f"{base}/{k[0]}/{k[1]}/{k[2]}")
        return k, None if r is None else np.frombuffer(codec.decode(r) if codec else r, np.uint8).reshape(c, c, c)
    with ThreadPoolExecutor(16) as ex:
        for k, a in ex.map(one, keys):
            if a is None: continue
            lo = [k[i] * c for i in range(3)]; o = (z0, y0, x0)
            s = tuple(slice(max(o[i], lo[i]) - lo[i], min(o[i] + n, lo[i] + c) - lo[i]) for i in range(3))
            d = tuple(slice(max(o[i], lo[i]) - o[i], min(o[i] + n, lo[i] + c) - o[i]) for i in range(3))
            out[d] = a[s]
    return out


def reserved_ok(box):
    line = f"PHercParis4 {SCAN} {box[0]} {box[1]} {box[2]} {box[0] + A.side} {box[1] + A.side} {box[2] + A.side}\n"
    r = subprocess.run([A.reserved, "-t", A.table, "-r", "-l", LOG, "-"], input=line, text=True, capture_output=True)
    return r.returncode == 0


def bilin(G, r, c):   # G (h, w[, k]) at fractional rows r, cols c
    r0 = np.clip(np.floor(r).astype(int), 0, G.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, G.shape[1] - 2)
    fr, fc = r - r0, c - c0
    if G.ndim == 3: fr, fc = fr[..., None], fc[..., None]
    return G[r0, c0] * (1 - fr) * (1 - fc) + G[r0 + 1, c0] * fr * (1 - fc) + G[r0, c0 + 1] * (1 - fr) * fc + G[r0 + 1, c0 + 1] * fr * fc


rng = np.random.default_rng(A.seed)
segs = sorted(glob.glob(A.labels + "/*/"))
if A.segs: segs = [s for s in segs if os.path.basename(s[:-1]) in A.segs.split(",")]
for seg in segs:
    name = os.path.basename(seg[:-1]); m = glob.glob(seg + "mesh/*-on-20260411134726-2.4um.tifxyz")
    if not m: continue
    X, Y, Zc = (tifffile.imread(f"{m[0]}/{c}.tif").astype(np.float64) for c in "xyz")
    P = np.stack([Zc, Y, X], -1); ok = (Zc > 0) & np.isfinite(Zc)
    lab = glob.glob(seg + "ink-labels/*/*/")[0]
    ink0, sup0 = zarr.open(lab + "inklabels.zarr", mode="r")["0"], zarr.open(lab + "supervision.zarr", mode="r")["0"]
    # coarse normals: cross of the grid's row and column steps
    du = np.zeros_like(P); dv = np.zeros_like(P); du[:, :-1] = P[:, 1:] - P[:, :-1]; du[:, -1] = du[:, -2]; dv[:-1] = P[1:] - P[:-1]; dv[-1] = dv[-2]
    Nn = np.cross(du, dv); Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
    # candidate centres: supervised coarse nodes (the label at the node), outside the band with a box's margin
    sup2, ink2 = zarr.open(lab + "supervision.zarr", mode="r")["2"], zarr.open(lab + "inklabels.zarr", mode="r")["2"]
    rr, cc = np.nonzero(ok); h = A.side // 2
    zz = Zc[rr, cc]; keep = ((zz + h < BAND[0]) | (zz - h >= BAND[1])) & (zz - h >= 0) & (zz + h < SHAPE[0])
    rr, cc = rr[keep], cc[keep]
    s2 = np.asarray(sup2[:, :]); i2 = np.asarray(ink2[:, :])
    lr, lc = np.minimum(rr * 5, s2.shape[0] - 1), np.minimum(cc * 5, s2.shape[1] - 1)
    sv = s2[lr, lc] > 127; iv = i2[lr, lc] > 127
    pick = []
    for want in (True, False):
        idx = np.nonzero(sv & (iv == want))[0]
        if len(idx): pick += [(int(j), want) for j in rng.choice(idx, size=min(A.n // 2, len(idx)), replace=False)]
    for k, (j, want) in enumerate(pick):
        ctr = P[rr[j], cc[j]]; box = [int(round(ctr[i])) - h for i in range(3)]
        if not reserved_ok(box): print(f"# {name} {k}: box {box} refused by reserved", file=sys.stderr); continue
        # the coarse cells within the box (+ RFAR), densified x20 to label level 0
        lo, hi = np.array(box) - RFAR - 2, np.array(box) + A.side + RFAR + 2
        inb = ok & np.all((P >= lo) & (P < hi), -1)
        cr, cc2 = np.nonzero(inb[:-1, :-1] & inb[1:, :-1] & inb[:-1, 1:] & inb[1:, 1:] | inb[:-1, :-1])
        cells = [(a, b) for a, b in zip(cr, cc2) if ok[a, b] and ok[a + 1, b] and ok[a, b + 1] and ok[a + 1, b + 1]]
        if not cells: continue
        r0, r1 = min(a for a, _ in cells) * 20, (max(a for a, _ in cells) + 1) * 20
        c0, c1 = min(b for _, b in cells) * 20, (max(b for _, b in cells) + 1) * 20
        li = np.asarray(ink0[r0:r1, c0:c1]); ls = np.asarray(sup0[r0:r1, c0:c1])
        sub = np.arange(40) / 40   # (half a label pixel: no holes where the surface is oblique)
        pts, nrm, lab_i, lab_s = [], [], [], []
        for a, b in cells:
            R, Cc = np.meshgrid(a + sub, b + sub, indexing="ij")
            pts.append(bilin(P, R, Cc).reshape(-1, 3)); nrm.append(bilin(Nn, R, Cc).reshape(-1, 3))
            yy, xx = (a * 20 - r0) + np.arange(40) // 2, (b * 20 - c0) + np.arange(40) // 2
            yy, xx = np.minimum(yy, li.shape[0] - 1), np.minimum(xx, li.shape[1] - 1)
            lab_i.append(li[np.ix_(yy, xx)].reshape(-1)); lab_s.append(ls[np.ix_(yy, xx)].reshape(-1))
        pts, nrm = np.concatenate(pts), np.concatenate(nrm); nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
        toward = umb_yx(pts[:, 0]) - pts[:, 1:]   # (the recto: the normal's y x part toward the umbilicus)
        nrm *= np.where(np.sum(nrm[:, 1:] * toward, -1) < 0, -1.0, 1.0)[:, None]
        lab_i, lab_s = np.concatenate(lab_i), np.concatenate(lab_s)
        # splat along the normal, the nearest offset winning
        V = A.side; dist = np.full(V ** 3, 255, np.uint8); nor = np.full((3, V ** 3), 127, np.uint8); hum = np.zeros(V ** 3, np.uint8); hsup = np.zeros(V ** 3, np.uint8)
        for d in sorted(np.arange(-RFAR, RFAR + 0.25, 0.5), key=lambda v: -abs(v)):
            q = np.rint(pts + d * nrm - np.array(box)).astype(int); s = np.all((q >= 0) & (q < V), 1)
            f = (q[s, 0] * V + q[s, 1]) * V + q[s, 2]
            dist[f] = np.uint8(128 + 4 * d); nor[:, f] = np.rint((nrm[s].T[::-1] + 1) * 127.5).astype(np.uint8)   # (x y z order)
            hum[f] = lab_i[s] > 127; hsup[f] = lab_s[s] > 127
        M = (dist != 255) & (np.abs(dist.astype(np.int16) - 128 - 4 * A.ink_off) <= 4 * A.shell)
        ct = read_box(CT, 128, *box, V, False).reshape(-1)
        dg = read_box(DG, 256, *box, V, True).reshape(-1)
        known = M.astype(np.uint8); p = np.where(hsup > 0, hum * 255, dg).astype(np.uint8) * M
        planes = [ct, M.astype(np.uint8), np.full(V ** 3, 127, np.uint8), np.full(V ** 3, 127, np.uint8), dist, nor[0], nor[1], nor[2], known, p]
        hdr = b"INKP1\0\0\0" + np.array([V, STYLE, 10], np.int32).tobytes(); hdr += b"\0" * (64 - len(hdr))
        path = os.path.join(A.out, f"ip-{name}-{k:03d}.zst")
        raw = hdr + b"".join(x.tobytes() for x in planes)   # (the frame records its size: inkpaint.c reads it)
        subprocess.run(["zstd", "-q", "-f", "-9", f"--stream-size={len(raw)}", "-o", path], input=raw, check=True)
        json.dump({"scroll": "PHercParis4", "scan": SCAN, "box_zyx": box, "side": V, "segment": name, "centre_ink": bool(want),
                   "shell_r": A.shell, "ink_off": A.ink_off, "umbilicus": os.path.basename(A.umb), "style": STYLE, "sources": SRC.split(","), "ink": "human label where supervised, else dg v3-78k map",
                   "phase": "none (127)", "shell_voxels": int(M.sum()), "human_supervised": int((hsup > 0).sum()), "seed": A.seed},
                  open(path[:-4] + ".json", "w"), indent=1)
        print(f"{path}\t{SRC}", flush=True)
