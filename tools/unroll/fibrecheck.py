"""fibrecheck.py AFVDIR PHASE.npy PZ0 Z0 Y0 X0 D H W OUTDIR [VOLWARP]: winding phase against papyrus fibres (qual's AFV model V2, mega afv).
A fibre lies on one sheet, so the winding phase is constant along it. Box Z0 Y0 X0 D H W in scan voxels (even), the phase on
the half-res grid (uw sync; slab from z_half PZ0). Fibre voxels: horizontal-class probability >= 0.5 (h), the unit axis (dx dy dz).
  tangency: |grad phi . d| / |grad phi| at fibre voxels (0: the iso-phase surfaces contain the fibre);
  traces: streamlines along d at full resolution from seeds (h >= 0.6 and centre >= 0.3 on an 8-voxel lattice, up to
          60000), up to 100 voxels each way while h >= 0.3, kept when 40 voxels or longer; along each, the wrapped phase drift |sum wrap(d phi)| (a fibre that leaves its sheet: > 0.5,
          a switch, or a fibre the model put across sheets) and the label jump |phi(end) - phi(start) - sum wrap(d phi)|
          (> 0.5: the labelling changes turn along one fibre: a label seam crossed).
Writes OUTDIR/fibre.txt and fibre_flags.npy (x y z (half-res, box-relative) of flagged trace midpoints, kind 1 drift / 2 label)."""
import sys, os, subprocess, numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
a = sys.argv
afv, P, pz0 = a[1], np.load(a[2], mmap_mode="r"), int(a[3]); Z0, Y0, X0, D, H, W = map(int, a[4:10]); out = a[10]
VW = a[11] if len(a) > 11 else "nwc/build/examples/volwarp"
os.makedirs(out, exist_ok=True)
def dump(nm):
    f = f"{out}/_{nm}.u8"
    subprocess.run([VW, "dump", f"{afv}/{nm}", str(Z0), str(Y0), str(X0), str(D), str(H), str(W), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(D, H, W)[::2, ::2, ::2].copy(); os.remove(f); return v
h = dump("h").astype(np.float32) / 255; c = dump("c").astype(np.float32) / 255
d = np.stack([(dump(n).astype(np.float32) - 128) / 127 for n in ("dx", "dy", "dz")], -1)   # x y z
d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
d = d[..., ::-1]   # z y x
zh, yh, xh = Z0 // 2 - pz0, Y0 // 2, X0 // 2
ph = P[zh:zh + D // 2, yh:yh + H // 2, xh:xh + W // 2].astype(np.float32) / 128
ph[P[zh:zh + D // 2, yh:yh + H // 2, xh:xh + W // 2] == -32768] = np.nan
def wrap(x): return x - np.round(x)
g = np.stack([wrap(np.gradient(ph, axis=k)) for k in range(3)], -1)   # (raw gradient; label seams give +-1 spikes: wrapped)
gn = np.linalg.norm(g, axis=-1)
fib = (h >= 0.5) & np.isfinite(gn) & (gn > 1e-3)
cosv = np.abs(np.sum(g * d, -1))[fib] / gn[fib]
# traces, full resolution, all seeds at once
def dumpf(nm):
    f = f"{out}/_{nm}.u8"
    subprocess.run([VW, "dump", f"{afv}/{nm}", str(Z0), str(Y0), str(X0), str(D), str(H), str(W), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(D, H, W); os.remove(f); return v
hf = dumpf("h"); cf = dumpf("c")
df = np.stack([dumpf(n) for n in ("dz", "dy", "dx")], 0)   # z y x, u8 128 + 127 d
fibf = (hf >= 153) & (cf >= 77)
lat = np.zeros_like(fibf); lat[4::8, ::8, ::8] = True
S = np.argwhere(fibf & lat).astype(np.float32)
rng = np.random.default_rng(0)
if len(S) > 60000: S = S[rng.choice(len(S), 60000, replace=False)]
shp = np.array(hf.shape, np.float32)
def dirs(p):
    v = np.stack([map_coordinates(df[k], p.T, order=1, mode="nearest") for k in range(3)], 1).astype(np.float32) - 128
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def phase_at(p):   # half-res phase, nearest
    q = np.round(p / 2).astype(int); q = np.minimum(q, np.array(ph.shape) - 1)
    return ph[q[:, 0], q[:, 1], q[:, 2]]
NS = 100
paths = np.full((len(S), 2 * NS + 1, 3), np.nan, np.float32); paths[:, NS] = S
for sgn in (1, -1):
    p = S.copy(); v = dirs(p) * sgn; alive = np.ones(len(S), bool)
    for t in range(1, NS + 1):
        q = p + v
        ok = alive & np.all(q >= 0, 1) & np.all(q <= shp - 1, 1)
        hv = np.zeros(len(S)); hv[ok] = map_coordinates(hf, q[ok].T, order=1)
        ok &= hv >= 77
        nv = dirs(q); flip = np.sum(nv * v, 1) < 0; nv[flip] *= -1
        p = np.where(ok[:, None], q, p); v = np.where(ok[:, None], nv, v); alive = ok
        paths[ok, NS + sgn * t] = q[ok]
res = []
for i in range(len(S)):
    pp = paths[i][np.isfinite(paths[i, :, 0])]
    if len(pp) < 40: continue
    v = phase_at(pp)
    if not np.isfinite(v).all(): continue
    dw = wrap(np.diff(v)); drift = abs(dw.sum()); lab = abs(v[-1] - v[0] - dw.sum())
    res.append((drift, lab, len(pp), *(pp[len(pp) // 2][::-1] / 2)))
R = np.array(res) if res else np.zeros((0, 6)); np.save(f"{out}/traces.npy", R)
fl = []
for r in R:
    if r[0] > 0.5: fl.append((r[3], r[4], r[5], 1))
    if r[1] > 0.5: fl.append((r[3], r[4], r[5], 2))
np.save(f"{out}/fibre_flags.npy", np.array(fl, np.float32).reshape(-1, 4))
s = (f"box {Z0} {Y0} {X0} {D}x{H}x{W} (half-res {h.shape}); fibre voxels (h >= 0.5) {fib.sum()} ({fib.mean():.1%})\n"
     f"tangency |grad phi . d| / |grad phi|: p50 {np.median(cosv):.3f} p90 {np.percentile(cosv, 90):.3f}; > 0.5: {(cosv > 0.5).mean():.1%} "
     f"(random directions: p50 0.5)\n"
     f"traces {len(R)} (length p50 {np.median(R[:, 2]) if len(R) else 0:.0f} vox): drift > 0.5 turn {(R[:, 0] > 0.5).mean() if len(R) else 0:.1%}, "
     f"drift p50 {np.median(R[:, 0]) if len(R) else 0:.3f}; label jump > 0.5 {(R[:, 1] > 0.5).mean() if len(R) else 0:.1%}\n")
open(f"{out}/fibre.txt", "w").write(s); print(s)
