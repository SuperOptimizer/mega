"""vcdbchk.py [N (40)] [--split held] [--level 0]: does volcomp's decode-side deblock bring our lossy scroll copies closer to the raw
scan? sr4's pairs (/data/mega/sr4pairs/index.tsv, deg kind, the split's first N) give scan + level-0 boxes; each box is read from the
NAS volcomp copy (NAS_VOLCOMP; L0 is q 8, L1 q 4) plain and deblocked (volcomp_deblock_ex, zero guard, on the region grown to the
16-grid plus one block a side, as nwc's nt_arr_read now does), and fetched raw from the open-data bucket. PSNR to raw over the
box's non-zero raw voxels, at level 0 and after a 4^3 mean (what a 9.362 um view of it keeps); and the block-face share of the error.
CPU only; run from a mega checkout on forlindesk2 (tools/libvcshim.so with vc_deblock), niced.
12-19 (vs raw S3): L0 q8, 40 held 0814 boxes: 36.32 -> 36.58 dB (+0.26, all better; block faces +0.63), 4^3 mean 47.14 -> 46.86;
20 train 0009B boxes: 35.77 -> 35.99, 4^3 mean 46.86 -> 46.70; L1 q4, 20 held: 34.33 -> 34.34 (+0.01), 4^3 mean 51.71 -> 51.70."""
import ctypes, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr4pairs import fetch_box, NasArr, nas_path
import vccodec

a = sys.argv[1:]
def opt(k, d):
    global a
    if k in a: i = a.index(k); v = a[i + 1]; a = a[:i] + a[i + 2:]; return v
    return d
SPLIT = opt("--split", "held"); LV = int(opt("--level", "0")); N = int(a[0]) if a else 40
L = vccodec._L
L.vc_deblock.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SS = {}
for ln in open(os.path.join(ROOT, "data/sslsources.tsv")):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.rstrip("\n").split("\t"); SS[(f[1], f[2])] = dict(scroll=f[1], scan=f[2], um=float(f[3]), url=f[6].rstrip("/"))
Q = {0: 8.0, 1: 4.0, 2: 2.0}[LV]

def psnr(x, r, m):
    e = ((x.astype(np.float64) - r) ** 2)[m].mean(); return 10 * np.log10(255 ** 2 / max(e, 1e-9))
def pool4(v):
    n = [s // 4 * 4 for s in v.shape]; v = v[:n[0], :n[1], :n[2]].astype(np.float64)
    return v.reshape(n[0] // 4, 4, n[1] // 4, 4, n[2] // 4, 4).mean((1, 3, 5))

rows = [l.rstrip("\n").split("\t") for l in open("/data/mega/sr4pairs/index.tsv") if not l.startswith("#")]
rows = [r for r in rows if r[1] == SPLIT and r[2] == "deg"][:N]
R = []
for r in rows:
    m = json.load(open(os.path.join(r[7], "meta.json"))); S = SS.get((m["scroll"], m["scan"]))
    if not S: continue
    S = dict(S); p = nas_path(S)
    if not p: print(f"{r[0]}: not on the NAS", flush=True); continue
    b = m["hr_box_l0"]; o = [x >> LV for x in b[:3]]; n = [(b[3 + i] - b[i]) >> LV for i in range(3)]
    A = NasArr(os.path.join(p, str(LV)))
    g0 = [max(o[i] // 16 * 16 - 16, 0) for i in range(3)]
    g1 = [min((o[i] + n[i] + 15) // 16 * 16 + 16, A.shape[i]) for i in range(3)]
    G = A.box(*g0, tuple(g1[i] - g0[i] for i in range(3)))
    sl = tuple(slice(o[i] - g0[i], o[i] - g0[i] + n[i]) for i in range(3))
    plain = G[sl].copy()
    D = np.ascontiguousarray(G); L.vc_deblock(D.ctypes.data, D.shape[0], D.shape[1], D.shape[2], Q); deb = D[sl]
    url = S["url"] + f"/{LV}"
    raw = fetch_box(url, *o, tuple(n)).astype(np.float64)
    msk = raw > 0
    if msk.mean() < 0.3: continue
    face = np.zeros(raw.shape, bool)
    for ax in range(3):
        idx = [slice(None)] * 3
        k = np.arange(raw.shape[ax]); f = ((k + o[ax]) % 16 == 0) | ((k + o[ax]) % 16 == 15)
        idx[ax] = f; face[tuple(idx)] = True
    p0, p1 = psnr(plain, raw, msk), psnr(deb, raw, msk)
    f0, f1 = psnr(plain, raw, msk & face), psnr(deb, raw, msk & face)
    rp = pool4(raw); q0, q1 = psnr(pool4(plain), rp, rp > 0), psnr(pool4(deb), rp, rp > 0)
    ch = float((plain != deb)[msk].mean())
    R.append((p0, p1, f0, f1, q0, q1, ch))
    print(f"{r[0]}: L{LV} q{Q:g}: PSNR {p0:.2f} -> {p1:.2f} dB (block faces {f0:.2f} -> {f1:.2f}); 4^3 mean {q0:.2f} -> {q1:.2f}; {ch:.3f} of voxels changed", flush=True)
R = np.array(R)
if len(R):
    d = R[:, 1] - R[:, 0]
    print(f"== {len(R)} boxes, L{LV} (q{Q:g}): PSNR {R[:, 0].mean():.2f} -> {R[:, 1].mean():.2f} dB (mean gain {d.mean():+.3f}, min {d.min():+.3f}, max {d.max():+.3f}; "
          f"worse in {(d < 0).sum()}); block faces {R[:, 2].mean():.2f} -> {R[:, 3].mean():.2f}; 4^3 mean {R[:, 4].mean():.2f} -> {R[:, 5].mean():.2f}; "
          f"{R[:, 6].mean():.3f} of voxels changed")
