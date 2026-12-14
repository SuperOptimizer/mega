"""irtarget.py FRAGDIR [--png]: a fragment's IR photo as a dense, continuous ink target (M4's fragment-IR label source).

Input (tools/fragfetchir.py or fragfetch.sh, then tools/fragprep.py): FRAGDIR/{ir.png, mask.png, inklabels.png} on the surface map's
canvas (3.24 um px; the published IR is already aligned to it), FRAGDIR/surf.npz (the canvas's every 3rd pixel: positions and normals
in vol9 voxels) and vol9.zarr (9.362 um).

1. IR preprocessing on the canvas (papyrus = mask): flat field (the IR over a normalised gaussian of IRT_FLAT_MM, 10 mm), inverted so
   carbon ink is high; the papyrus baseline (normalised gaussian of IRT_BASE_MM, 5 mm, over the pixels not yet called ink, twice) subtracted, which takes out
   albedo and slow shading; the fibre texture smoothed (gaussian 2 px); scaled per fragment to [0, 1] (0 at the papyrus median,
   1 at the p99.7 of ink-like pixels).
2. The CT face: vol9 sampled along each surface point's normal (t = -6..+4); the papyrus side and depth are where the mean profile
   peaks (fragments: t -3..-2 on the -normal side). The face image (CT mean over the peak +-1) on the surface grid.
3. Registration check: the IR ink map shifted (+-8 grid px, 9.7 um each) against the CT face over the ink band (the ink's faint CT
   signal): the correlation peak's shift, globally and per 384 px tile (median / p90, um). (The non-rigid fix, fragir's reg2d port, comes next if the residual needs it.)
4. Targets: per surface point the IR ink (3x3 canvas mean), a confidence (inside the mask, >= 60 um from its edge), and a 3D target
   zarr on vol9's grid: ink splatted along the normal over the papyrus-side depth band (peak -1 .. peak +1), u8 = 1 + 254 ink,
   0 = no target (FRAGDIR/irtarget.zarr; irconf.zarr: 255 confident).
IRT_LABELS=1: the target is the binary inklabels.png softened (gaussian IRT_LSIG_UM, default 20 um, x1.25 clipped) instead of the IR.
5. Validation where binary labels exist: AUC of the IR ink against inklabels.png (on the surface points), and of the raw CT slab.
Writes FRAGDIR/irt.npz (pos, nrm, ir_ink, conf, ij, shape), irtarget.json (numbers) and with --png irt_*.png."""
import json, os, sys
import numpy as np
import zarr
from numcodecs import Blosc
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, binary_erosion, distance_transform_edt, sobel

Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]; PNG = "--png" in sys.argv
PJ = json.load(open(D + "/prep.json")) if os.path.exists(D + "/prep.json") else {}
PX = PJ.get("canvas_um", 3.24); STEP = PJ.get("pixel_step", 3)   # canvas px (um), surf.npz's points every STEP-th canvas px
BN = 2 if PX < 5 else 1   # binning for the IR filters (to >= 6.48 um)
FLAT_MM, BASE_MM = float(os.environ.get("IRT_FLAT_MM", 10.0)), float(os.environ.get("IRT_BASE_MM", 5.0))   # (flat field, papyrus baseline widths)

def ncv(a, m, s):   # normalised convolution: the gaussian mean of a over m
    return gaussian_filter(a * m, s) / np.maximum(gaussian_filter(m.astype(np.float32), s), 1e-3)

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))

# 1. the IR on a 2x-binned canvas (6.48 um px) for speed; filters in canvas px / 2
ir = np.array(Image.open(D + "/" + os.environ.get("IRT_IR", "ir.png")).convert("L"), np.float32)   # IRT_IR: e.g. ir_warp.png (fragir/applywarp.py)
mk = np.array(Image.open(D + "/mask.png").convert("L")) > 127
h, w = min(ir.shape[0], mk.shape[0]), min(ir.shape[1], mk.shape[1])
ir, mk = ir[:h, :w], mk[:h, :w]
b = lambda a: a[:h // BN * BN, :w // BN * BN].reshape(h // BN, BN, w // BN, BN).mean((1, 3))
irb, mb = b(ir), b(mk.astype(np.float32)) > 0.5
px = BN * PX
m = mb.astype(np.float32)
flat = irb / np.maximum(ncv(irb, m, FLAT_MM * 1000 / px), 1)
inv = (1 - flat) * m
inv = gaussian_filter(inv, 6.48 / px) * m
pap = m.copy()
for _ in range(2):
    base = ncv(inv, pap, BASE_MM * 1000 / px)
    ink0 = (inv - base) * m
    thr = np.percentile(ink0[mb], 80)
    pap = (mb & (ink0 < thr)).astype(np.float32)
base = ncv(inv, pap, BASE_MM * 1000 / px)
ink0 = (inv - base) * m
med = np.median(ink0[mb]); hi = np.percentile(ink0[mb], 99.7)
irink = np.clip((ink0 - med) / max(hi - med, 1e-6), 0, 1) * m
if os.environ.get("IRT_LABELS"):   # softened binary labels in place of the IR (0343P: its IR barely shows the ink, AUC 0.59 vs its labels)
    lbl = b((np.array(Image.open(D + "/inklabels.png").convert("L"))[:h, :w] > 127).astype(np.float32))
    irink = np.clip(gaussian_filter(lbl, float(os.environ.get("IRT_LSIG_UM", 20)) / px) * 1.25, 0, 1) * m
edge = distance_transform_edt(mb) * px >= 60
# back to the full canvas grid's every 3rd pixel (surf.npz's ij) by nearest
S = np.load(D + "/surf.npz")
ij = S["ij"]; pos = S["pos"]; nrm = S["nrm"]
cv, cu = np.minimum(ij[:, 0] * STEP // BN, irink.shape[0] - 1), np.minimum(ij[:, 1] * STEP // BN, irink.shape[1] - 1)
ir_pt = irink[cv, cu].astype(np.float32); conf = edge[cv, cu]; ir_flat = inv[cv, cu].astype(np.float32)
if os.environ.get("IRT_AUC_ONLY"):   # (a quick look at the preprocessing: the AUC against the binary labels and stop)
    y = S["ink"].astype(bool)
    print(f"{D} flat {FLAT_MM} mm base {BASE_MM} mm: AUC ir_ink {auc(ir_pt, y):.4f}, raw IR {auc(-S['ir'].astype(np.float32), y) if 'ir' in S else float('nan'):.4f}, ink mean {ir_pt.mean():.3f}")
    sys.exit(0)

# 2. the CT profile along the normal
v9 = zarr.open(D + "/vol9.zarr", mode="r")
rng = np.random.default_rng(0)
sel = rng.choice(len(pos), min(len(pos), 300000), replace=False)
lo = np.maximum(np.floor(pos[sel].min(0)).astype(int) - 8, 0); hi_ = np.minimum(np.ceil(pos[sel].max(0)).astype(int) + 9, np.array(v9.shape))
ts = np.arange(-6, 5)
def sample_ct(pts, nn, t, vol, o):
    return map_coordinates(vol, (pts + t * nn - o).T, order=1, mode="nearest").astype(np.float32)
# (the volume can be large: sample in z slabs of the selected points)
prof = np.zeros((len(ts), len(sel)), np.float32)
order = np.argsort(pos[sel, 0]); chunks = np.array_split(order, max(1, len(order) // 40000))
for c in chunks:
    p_, n_ = pos[sel][c], nrm[sel][c]
    a = np.maximum(np.floor(p_.min(0) - 8).astype(int), 0); e = np.minimum(np.ceil(p_.max(0) + 9).astype(int), np.array(v9.shape))
    blk = v9[a[0]:e[0], a[1]:e[1], a[2]:e[2]]
    for i, t in enumerate(ts): prof[i, c] = sample_ct(p_, n_, t, blk, a)
mp = prof.mean(1)
pk = int(ts[np.argmax(mp)])
band = [pk - 1, pk, pk + 1]
yl = S["ink"].astype(bool)[sel] if "ink" in S else None
ct_auc = {int(t): round(auc(prof[i], yl), 4) for i, t in enumerate(ts)} if yl is not None and yl.any() else {}

# 4. targets: the 3D splat over the band (all points, in z-sorted slabs), and negative shells around it (IRT_NEG: offsets from the
# peak, default -7..-3 and +2..+5 voxels: ink = 0 there; without them nothing tells a net that off-surface voxels carry no ink)
_ng = [float(x) for x in os.environ.get("IRT_NEG", "-7,-3,2,5").split(",")]
NEG_T = list(np.arange(_ng[0], _ng[1] + 0.01, 0.5)) + list(np.arange(_ng[2], _ng[3] + 0.01, 0.5))
_sm = np.concatenate([np.asarray(v9[z]).ravel()[::97] for z in np.linspace(0, v9.shape[0] - 1, 16).astype(int)]).astype(np.int64)
_h = np.bincount(_sm[_sm > 0], minlength=256).astype(np.float64); _p = _h / _h.sum(); _c = np.cumsum(_p); _mu = np.cumsum(_p * np.arange(256))
PAPT = float(np.argmax((_mu[-1] * _c - _mu) ** 2 / np.maximum(_c * (1 - _c), 1e-12)))   # papyrus / air (Otsu of the nonzero CT)
tz = zarr.open(D + "/irtarget.zarr", mode="w", shape=v9.shape, chunks=(128, 128, 128), dtype="u1",
               compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
cz = zarr.open(D + "/irconf.zarr", mode="w", shape=v9.shape, chunks=(128, 128, 128), dtype="u1",
               compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
for z0 in range(0, v9.shape[0], 128):
    z1 = min(z0 + 128, v9.shape[0])
    T = np.zeros((z1 - z0,) + v9.shape[1:], np.uint8); C = np.zeros_like(T)
    # where a negative may go: air or papyrus interior only - not within 2 voxels of any papyrus/air boundary, where every sheet's
    # face (another layer's inked one included) lies
    m0, m1 = max(z0 - 4, 0), min(z1 + 4, v9.shape[0])
    pap = gaussian_filter(np.asarray(v9[m0:m1]).astype(np.float32), 1.0) > PAPT
    okneg = ((distance_transform_edt(pap) > 2) | (distance_transform_edt(~pap) > 2))[z0 - m0:z0 - m0 + (z1 - z0)]
    for t in NEG_T:   # the negative shells: no ink off the surface (papyrus interior, air), confident; the band overwrites them
        q = np.rint(pos + (pk + t) * nrm).astype(int)
        k = (q[:, 0] >= z0) & (q[:, 0] < z1) & np.all(q >= 0, 1) & (q[:, 1] < v9.shape[1]) & (q[:, 2] < v9.shape[2])
        k[k] = okneg[q[k, 0] - z0, q[k, 1], q[k, 2]]
        T[q[k, 0] - z0, q[k, 1], q[k, 2]] = np.maximum(T[q[k, 0] - z0, q[k, 1], q[k, 2]], 1)
        np.maximum.at(C, (q[k, 0] - z0, q[k, 1], q[k, 2]), (conf[k] * 255).astype(np.uint8))
    for t in np.arange(band[0], band[-1] + 0.01, 0.5):
        q = np.rint(pos + t * nrm).astype(int)
        k = (q[:, 0] >= z0) & (q[:, 0] < z1) & np.all(q >= 0, 1) & (q[:, 1] < v9.shape[1]) & (q[:, 2] < v9.shape[2])
        val = (1 + 254 * ir_pt[k]).astype(np.uint8)
        np.maximum.at(T, (q[k, 0] - z0, q[k, 1], q[k, 2]), val)
        np.maximum.at(C, (q[k, 0] - z0, q[k, 1], q[k, 2]), (conf[k] * 255).astype(np.uint8))
    tz[z0:z1] = T; cz[z0:z1] = C

# 5. validation against the binary labels
res = {"peak_t": pk, "band": band, "profile_mean": [round(float(x), 2) for x in mp], "points": int(len(pos)),
       "confident": float(conf.mean()), "ir_ink_mean": float(ir_pt.mean())}
if "ink" in S and S["ink"].any():
    y = S["ink"].astype(bool)
    res["auc_irink_vs_labels"] = round(auc(ir_pt, y), 4)
    res["auc_irink_vs_labels_confident"] = round(auc(ir_pt[conf], y[conf]), 4)
    res["auc_rawir_vs_labels"] = round(auc(-S["ir"].astype(np.float32), y), 4) if "ir" in S else None
    res["auc_ct_t_vs_labels"] = ct_auc
# 3. registration check: CT face vs IR ink, tile NCC of gradient magnitudes on the surface grid
sh = tuple(S["shape"])
face = np.zeros(sh, np.float32); irg = np.zeros(sh, np.float32); fm = np.zeros(sh, bool)
fv = prof[[list(ts).index(t) for t in band if t in ts]].mean(0)
face[ij[sel, 0], ij[sel, 1]] = fv; fm[ij[sel, 0], ij[sel, 1]] = True
face = ncv(face, fm.astype(np.float32), 1.0)
ink_img = np.zeros(sh, np.float32); ink_img[ij[:, 0], ij[:, 1]] = ir_pt
full = np.zeros(sh, bool); full[ij[:, 0], ij[:, 1]] = True
cm = np.zeros(sh, bool); cm[ij[sel, 0], ij[sel, 1]] = conf[sel]
# the IR ink map shifted against the CT face (the ink's faint CT signal): the correlation peak's shift, globally and per 384 px tile
def corr_at(dy, dx, r0, r1, c0, c1):
    a0, a1, b0_, b1_ = max(r0, -dy, 0), min(r1, sh[0] - dy, sh[0]), max(c0, -dx, 0), min(c1, sh[1] - dx, sh[1])
    if a1 - a0 < 16 or b1_ - b0_ < 16: return np.nan
    f = face[a0:a1, b0_:b1_]; k = ink_img[a0 + dy:a1 + dy, b0_ + dx:b1_ + dx]; m_ = cm[a0:a1, b0_:b1_] & fm[a0:a1, b0_:b1_]
    if m_.sum() < 2000: return np.nan
    return float(np.corrcoef(f[m_], k[m_])[0, 1])
RS = 8
def best(r0, r1, c0, c1):
    g = np.array([[corr_at(dy, dx, r0, r1, c0, c1) for dx in range(-RS, RS + 1)] for dy in range(-RS, RS + 1)])
    if np.all(np.isnan(g)): return None
    i = np.nanargmax(g); dy, dx = np.unravel_index(i, g.shape)
    return float(g[dy, dx]), int(dy - RS), int(dx - RS), float(g[RS, RS])
gb = best(0, sh[0], 0, sh[1])
if gb:
    res["reg_global"] = {"corr_at_0": round(gb[3], 4), "corr_best": round(gb[0], 4), "shift_um": [round(gb[1] * STEP * PX, 1), round(gb[2] * STEP * PX, 1)]}
tl = []
for r0 in range(0, sh[0], 384):
    for c0 in range(0, sh[1], 384):
        t_ = best(r0, min(r0 + 384, sh[0]), c0, min(c0 + 384, sh[1]))
        if t_ and t_[0] > 0.02: tl.append(t_)
if tl:
    d = np.array([np.hypot(t_[1], t_[2]) for t_ in tl]) * STEP * PX
    res["reg_tiles"] = len(tl); res["reg_shift_um_median"] = round(float(np.median(d)), 1); res["reg_shift_um_p90"] = round(float(np.percentile(d, 90)), 1)
np.savez_compressed(D + "/irt.npz", pos=pos, nrm=nrm, ir_ink=ir_pt.astype(np.float16), conf=conf, ij=ij, shape=S["shape"])
json.dump(res, open(D + "/irtarget.json", "w"), indent=1)
print(D, json.dumps(res))
if PNG:
    def n8(a, msk):
        l, h_ = np.percentile(a[msk], [1, 99]) if msk.any() else (0, 1); return (np.clip((a - l) / max(h_ - l, 1e-6), 0, 1) * 255).astype(np.uint8)
    sc = 4
    Image.fromarray(n8(irb, mb)[::sc, ::sc]).save(D + "/irt_ir.png")
    Image.fromarray((irink * 255).astype(np.uint8)[::sc, ::sc]).save(D + "/irt_irink.png")
    Image.fromarray(n8(face, full)[::2, ::2]).save(D + "/irt_ctface.png")
    ov = np.stack([n8(face, full), n8(face, full), n8(face, full)], -1).astype(np.float32)
    ink_img = np.zeros(sh, np.float32); ink_img[ij[:, 0], ij[:, 1]] = ir_pt
    ov[..., 0] = np.maximum(ov[..., 0], ink_img * 255)
    Image.fromarray(ov.astype(np.uint8)[::2, ::2]).save(D + "/irt_overlay.png")
    if "ink" in S:
        lab = np.zeros(sh, np.uint8); lab[ij[:, 0], ij[:, 1]] = S["ink"] * 255
        Image.fromarray(np.concatenate([(ink_img * 255).astype(np.uint8), lab], 1)[::2, ::2]).save(D + "/irt_vs_labels.png")
