"""labdepth.py NAME=VOL9:IRTARGET ...: where an irt item puts its labels relative to the papyrus. Papyrus = CT smoothed (sigma 1) above
Otsu of the nonzero CT (the segitems sheet rule). Depth d = voxels inside papyrus (edt to air, >0) or -voxels out in air. Per item: ink and
not-ink label counts, ink fraction by d (<=0, 1, 2, 3, 4, >=5), ink median d, the local sheet half-thickness at ink (max d within 4 vox)
and rel = d / half-thickness (0 = face, 1 = middle); mean CT (raw) at ink / not ink. Big items: up to 6 blocks of 192^3 centred on
random ink voxels (Otsu per block)."""
import sys, numpy as np, zarr
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vccodec  # (volcomp vol9s)
from scipy.ndimage import gaussian_filter, distance_transform_edt, maximum_filter
def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))
def blocks(V, T):
    if np.prod(V.shape) <= 400 ** 3: yield V[:], T[:]; return
    B = 192; rng = np.random.default_rng(0); sh = np.array(V.shape); cs = np.array(T.chunks)
    # (ink voxels found chunk by chunk, a random sample of the chunks)
    got = []
    idx = [(i, j, k) for i in range(-(-sh[0] // cs[0])) for j in range(-(-sh[1] // cs[1])) for k in range(-(-sh[2] // cs[2]))]
    for n in rng.permutation(len(idx)):
        lo = np.array(idx[n]) * cs; t = T[lo[0]:lo[0] + cs[0], lo[1]:lo[1] + cs[1], lo[2]:lo[2] + cs[2]]
        w = np.argwhere(t >= 128)
        if len(w) > 200: got.append(lo + w[rng.integers(len(w))])
        if len(got) >= 6: break
    for c in got:
        lo = np.clip(c - B // 2, 0, np.maximum(sh - B, 0)); hi = np.minimum(lo + B, sh)
        yield V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], T[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
print("name\tnink\tnnot\td<=0\td1\td2\td3\td4\td>=5\tmed_d\tmed_half\tmed_rel\tct_ink\tct_not")
for a in sys.argv[1:]:
    nm, r = a.split("=", 1); vp, tp = r.split(":")
    V = zarr.open(vp, mode="r"); T = zarr.open(tp, mode="r")
    DI, HI, CI, CN = [], [], [], []
    for v, t in blocks(V, T):
        nz = v[v > 0]
        if nz.size < 1000: continue
        pap = gaussian_filter(v.astype(np.float32), 1.0) > otsu(nz)
        d = (distance_transform_edt(pap) - distance_transform_edt(~pap)).astype(np.float32)   # >0 inside
        half = maximum_filter(d, size=9)
        ik, nk = t >= 128, (t >= 1) & (t < 128)   # (soft irt: 1 + 254 p)
        DI.append(d[ik]); HI.append(half[ik]); CI.append(v[ik].astype(np.float32)); CN.append(v[nk].astype(np.float32))
    di = np.concatenate(DI) if DI else np.zeros(0)
    if len(di) == 0: print(f"{nm}\t0"); continue
    hl = np.concatenate(HI); ci = np.concatenate(CI); cn = np.concatenate(CN)
    hb = np.bincount(np.clip(np.ceil(di), 0, 5).astype(int), minlength=6) / len(di)
    rel = di / np.maximum(hl, 1)
    print(f"{nm}\t{len(di)}\t{len(cn)}\t" + "\t".join(f"{x:.2f}" for x in hb) + f"\t{np.median(di):.2f}\t{np.median(hl):.2f}"
          f"\t{np.median(rel):.2f}\t{ci.mean():.1f}\t{cn.mean() if len(cn) else float('nan'):.1f}", flush=True)
