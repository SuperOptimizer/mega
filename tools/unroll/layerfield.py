"""layerfield.py CTARR AFVOUT UMB Z0 Y0 X0 D H W OUTDIR [VOLWARP]: a dense H/V label for every papyrus voxel (v0).
(1) Geometry: papyrus = CT > Otsu; sheet normal n = the dominant eigenvector of the CT gradient structure tensor (sigma 1, rho 4),
    oriented away from the umbilicus; d_in / d_out = papyrus run length from the voxel towards / away from the umbilicus along n
    (<= 10 voxels). The recto H layer faces the umbilicus (AFV: V lies 0-4.5 voxels outside H), so p_geom(H) = sigmoid((d_out - d_in) / 1).
(2) Direction: the fibre-scale structure tensor (sigma 0.7, rho 2): its weakest eigenvector t is the local fibre axis, coherence
    c = (l2 - l1) / (l2 + l1 + eps); V when t is within 30 deg of z, H when t is within 30 deg of the plane normal to z and
    tangent to the sheet (|t . n| < 0.5): p_dir(H) = 0.5 + 0.5 c (cos^2 angle(t, z) mapped: z-aligned -> V).
(3) Fuse: logit p(H) = 1.5 logit p_geom + 1.0 logit p_dir + 3 (AFV h - AFV v) where AFV fires, then a normalised Gaussian
    smoothing (sigma 1.5) inside papyrus. Writes OUTDIR/pH.u8 (round 255 p(H), 0 off papyrus), dir.u8 [3][...] (128 + 127 t),
    coh.u8, report.txt and layer_z*.png (CT | p(H): H red / V green | AFV h/v).
Checks: agreement with AFV where it fires (h or v >= 0.5); flips across sheets: along +n from each inner sheet boundary voxel, the
number of H/V changes before leaving papyrus (1 = H then V, the model); resolution: AFV h and v by signed depth in the sheet."""
import sys, os, subprocess, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, sobel
a = sys.argv
CTA, AFV = a[1], a[2]; U = np.loadtxt(a[3]); Z0, Y0, X0, D, H, W = map(int, a[4:10]); out = a[10]; VW = a[11] if len(a) > 11 else "nwc/build/examples/volwarp"
os.makedirs(out, exist_ok=True)
log = open(f"{out}/report.txt", "w")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
def dump(arr):
    f = f"{out}/_d.u8"; subprocess.run([VW, "dump", arr, str(Z0), str(Y0), str(X0), str(D), str(H), str(W), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(D, H, W); os.remove(f); return v
SC = int(os.environ.get("SC", "1"))   # CT level finer than the AFV / umbilicus level by SC (L0 vs L2: 4)
ct = dump(CTA).astype(np.float32)
def dump_afv(arr):
    if SC == 1: return dump(arr)
    b = [Z0 // SC, Y0 // SC, X0 // SC, -(-D // SC) + 1, -(-H // SC) + 1, -(-W // SC) + 1]
    f = f"{out}/_a.u8"; subprocess.run([VW, "dump", arr] + [str(x) for x in b] + [f], check=True)
    v = np.fromfile(f, np.uint8).reshape(b[3], b[4], b[5]); os.remove(f)
    v = v.repeat(SC, 0).repeat(SC, 1).repeat(SC, 2)
    o = (Z0 % SC, Y0 % SC, X0 % SC); return v[o[0]:o[0] + D, o[1]:o[1] + H, o[2]:o[2] + W]
ah = dump_afv(f"{AFV}/h").astype(np.float32) / 255; av = dump_afv(f"{AFV}/v").astype(np.float32) / 255
U = U * SC
hist, be = np.histogram(ct[ct > 0], 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
bt = (m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1); thr = c_[np.argmax(bt[:-1])]
pap = ct > thr
say(f"box {Z0} {Y0} {X0} {D}x{H}x{W}: Otsu {thr:.0f}, papyrus {pap.mean():.1%}")
def tensor(sig, rho):
    g = gaussian_filter(ct, sig)
    gz, gy, gx = np.gradient(g)
    T = {}
    for k, (p, q) in {"zz": (gz, gz), "yy": (gy, gy), "xx": (gx, gx), "zy": (gz, gy), "zx": (gz, gx), "yx": (gy, gx)}.items():
        T[k] = gaussian_filter(p * q, rho)
    M = np.stack([np.stack([T["zz"], T["zy"], T["zx"]], -1), np.stack([T["zy"], T["yy"], T["yx"]], -1), np.stack([T["zx"], T["yx"], T["xx"]], -1)], -2)
    return M
zz, yy, xx = np.meshgrid(np.arange(D) + Z0, np.arange(H) + Y0, np.arange(W) + X0, indexing="ij")
uy = np.interp(zz, U[:, 0], U[:, 1]); ux = np.interp(zz, U[:, 0], U[:, 2])
rad = np.stack([np.zeros_like(uy), yy - uy, xx - ux], -1).astype(np.float32); rad /= np.maximum(np.linalg.norm(rad, axis=-1, keepdims=True), 1e-6)
del zz, yy, xx, uy, ux
idx = np.nonzero(pap)
# (1) normal
M = tensor(1.0 * SC, 4.0 * SC)[idx]; wv, ev = np.linalg.eigh(M); del M
n = ev[:, :, 2]; n *= np.sign(np.sum(n * rad[idx], 1) + 1e-9)[:, None]
P = np.stack(idx, 1).astype(np.float32)
papf = pap.astype(np.float32)
def run(sign):
    dist = np.zeros(len(P), np.float32); alive = np.ones(len(P), bool)
    for s in range(1, 10 * SC + 1):
        q = P + sign * s * n
        v = map_coordinates(papf, q.T, order=1, mode="constant", cval=0) > 0.5
        alive &= v; dist += alive
    return dist
d_in, d_out = run(-1), run(1)
pg = 1 / (1 + np.exp(-(d_out - d_in) / (1.0 * SC)))
# (2) fibre direction
M = tensor(0.7 * max(1, SC / 2), 2.0 * SC)[idx]; wv, ev = np.linalg.eigh(M); del M
t = ev[:, :, 0]; coh = (wv[:, 1] - wv[:, 0]) / (wv[:, 1] + wv[:, 0] + 1e-6)
tz = np.abs(t[:, 0]); tn = np.abs(np.sum(t * n, 1))
pdir = np.clip(0.5 + 0.5 * coh * np.where(tz > np.cos(np.radians(30)), -1, np.where((tz < np.sin(np.radians(30))) & (tn < 0.5), 1, 0)), 0.02, 0.98)
# (3) fuse
lg = lambda p: np.log(p / (1 - p))
afh, afv_ = ah[idx], av[idx]
fires = (afh >= 0.5) | (afv_ >= 0.5)
B16 = 16 * SC; blk = ((idx[0] // B16 + idx[1] // B16 + idx[2] // B16) % 2 == 1)   # held-out blocks: AFV not used there, only scored
L = 1.5 * lg(np.clip(pg, 0.02, 0.98)) + 1.0 * lg(pdir) + 3 * np.where(fires & ~blk, afh - afv_, 0) * 2
Lv = np.zeros((D, H, W), np.float32); Lv[idx] = L
Ls = gaussian_filter(Lv, 1.5 * SC) / np.maximum(gaussian_filter(papf, 1.5 * SC), 1e-3)
pH = 1 / (1 + np.exp(-Ls[idx]))
# checks
conf = (pH > 0.8) | (pH < 0.2)
say(f"coverage: confident label (p > 0.8 or < 0.2) on {conf.mean():.1%} of papyrus voxels; H share {(pH > 0.5).mean():.1%}")
for nm, p in (("geometry", pg), ("direction", pdir), ("fused", pH)):
    lab = p > 0.5; ok = fires
    agree = (lab[ok] == (afh[ok] > afv_[ok])).mean()
    if nm == "fused":
        hb = ok & blk; say(f"  fused, held-out 16^3 blocks (AFV not fused there): {(lab[hb] == (afh[hb] > afv_[hb])).mean():.1%}; in-sample blocks {(lab[ok & ~blk] == (afh[ok & ~blk] > afv_[ok & ~blk])).mean():.1%}")
    say(f"  {nm}: agreement with AFV where it fires ({fires.mean():.1%} of papyrus): {agree:.1%} (H {(lab[ok & (afh > afv_)]).mean():.1%}, V {(~lab[ok & (afh <= afv_)]).mean():.1%})")
# resolution: AFV h / v by signed depth (d_in - d_out: negative = inner half)
dep = (d_in - d_out).astype(int)
th = (d_in + d_out)
m = th <= 10 * SC
say("AFV by depth across the sheet (d_in - d_out, voxels; sheets <= 10 vox thick): depth | voxels | mean h | mean v")
for k in range(-6 * SC, 7 * SC, 2 * SC):
    s = m & (dep >= k) & (dep < k + 2 * SC)
    if s.sum() > 1000: say(f"  {k:+3d}..{k + 2 * SC - 1:+d}: {s.sum():9d}  h {afh[s].mean():.3f}  v {afv_[s].mean():.3f}")
say(f"sheet thickness (d_in + d_out + 1) p25/p50/p75: {np.percentile(th[m] + 1, 25):.0f} / {np.percentile(th[m] + 1, 50):.0f} / {np.percentile(th[m] + 1, 75):.0f} vox")
# flips across sheets: from inner boundary voxels (d_in == 0) march out along n, count label changes
pHv = np.zeros((D, H, W), np.float32); pHv[idx] = pH
st = np.nonzero(d_in == 0)[0][::7]
flips = np.zeros(len(st), int); prev = pH[st] > 0.5; alive = np.ones(len(st), bool); first = prev.copy()
for s in range(1, 10 * SC + 1):
    q = P[st] + s * n[st]
    inp = map_coordinates(papf, q.T, order=1, mode="constant") > 0.5
    lab = map_coordinates(pHv, q.T, order=1, mode="constant") > 0.5
    alive &= inp
    flips += alive & (lab != prev); prev = np.where(alive, lab, prev)
say(f"across-sheet profiles from the inner face ({len(st)}): start H {first.mean():.1%}; label changes 0: {(flips == 0).mean():.1%}, 1: {(flips == 1).mean():.1%}, 2+: {(flips >= 2).mean():.1%} "
    f"(model: H then V = 1 change; H->V among 1-change profiles {(first & (flips == 1)).sum() / max((flips == 1).sum(), 1):.1%})")
# outputs
o = np.zeros((D, H, W), np.uint8); o[idx] = np.round(255 * pH).astype(np.uint8); o.tofile(f"{out}/pH.u8")
dv = np.zeros((3, D, H, W), np.uint8)
for k in range(3): dv[k][idx] = np.round(128 + 127 * t[:, k] * np.sign(t[:, 0] + 1e-9)).astype(np.uint8)
dv.tofile(f"{out}/dir.u8")
cv = np.zeros((D, H, W), np.uint8); cv[idx] = np.round(255 * np.clip(coh, 0, 1)).astype(np.uint8); cv.tofile(f"{out}/coh.u8")
for zc in (D // 2,):
    g = np.clip((ct[zc] - np.percentile(ct[zc], 1)) / (np.percentile(ct[zc], 99.5) - np.percentile(ct[zc], 1)), 0, 1) * 220
    A = np.stack([g, g, g], -1)
    B = A * 0.35; ph = pHv[zc]; pp = pap[zc]
    B[..., 0] += pp * 220 * ph; B[..., 1] += pp * 220 * (1 - ph)
    C = A * 0.5; C[..., 0] += ah[zc] * 200; C[..., 1] += av[zc] * 200
    img = np.concatenate([A, np.full((H, 4, 3), 255), B, np.full((H, 4, 3), 255), C], 1).clip(0, 255).astype(np.uint8)
    from PIL import Image
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(f"{out}/layer_z{Z0 + zc}.png")
    say(f"{out}/layer_z{Z0 + zc}.png")
