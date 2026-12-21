"""afvscore.py AFVFILE AFVOUT CTZARR Z0 Y0 X0 S OUTPNG [VOLWARP]: mega afv's fibres (AFVOUT: h v c dx dy dz) against qual's AFV polylines
(AFVFILE, SQLite; level-0 XYZ voxels of the same scan) in the box Z0 Y0 X0 + S^3. Model centreline: voxels with centre >= 0.5 and
H or V probability >= 0.5. Polylines resampled every 0.5 voxel inside the box.
  recall: polyline samples with a model centreline voxel within 2 voxels; precision: model centreline voxels within 2 voxels of a
  polyline (qual's set keeps fibres >= its minimum length only: a lower bound); direction: angle between the polyline tangent and the
  model axis at the sample's voxel (axes: 0..90 deg); class: the model's H-vs-V (argmax of the two) against the polyline's family,
  at samples where the model sees a fibre (H or V >= 0.5). OUTPNG: CT, model H red / V green, polylines (H yellow, V cyan) on the
  box's middle z slice and middle y slice."""
import sys, os, sqlite3, subprocess, numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image
a = sys.argv
afvf, out, ctz = a[1], a[2], a[3]; Z0, Y0, X0, S = map(int, a[4:8]); png = a[8]; VW = a[9] if len(a) > 9 else "nwc/build/examples/volwarp"
def dump(arr):
    f = png + ".tmp.u8"
    subprocess.run([VW, "dump", arr, str(Z0), str(Y0), str(X0), str(S), str(S), str(S), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(S, S, S); os.remove(f); return v
h, v, c = dump(f"{out}/h"), dump(f"{out}/v"), dump(f"{out}/c")
d = np.stack([dump(f"{out}/{n}") for n in ("dx", "dy", "dz")], -1).astype(np.float32) - 128
d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
ct = dump(ctz)
db = sqlite3.connect(f"file:{afvf}?mode=ro", uri=True)
fam = dict(db.execute("select id, family from fibers"))
lo = np.array([X0, Y0, Z0], float); hi = lo + S
segs = {}
for fid, fs, blob in db.execute("select fiber_id, first_segment, points from blocks order by fiber_id, first_segment"):
    q = np.frombuffer(blob, "<f8").reshape(-1, 3)
    if not ((q >= lo - 2) & (q < hi + 2)).all(1).any(): continue
    segs.setdefault(fid, []).append(q)
samp, tang, famv = [], [], []
for fid, qs in segs.items():
    for q in qs:
        for i in range(len(q) - 1):
            p0, p1 = q[i], q[i + 1]; L = np.linalg.norm(p1 - p0)
            if L < 1e-9: continue
            n = max(1, int(np.ceil(L / 0.5)))
            t = (np.arange(n) / n)[:, None]; pts = p0 + t * (p1 - p0)
            ins = ((pts >= lo) & (pts < hi)).all(1)
            if ins.any():
                samp.append(pts[ins]); tang.append(np.repeat(((p1 - p0) / L)[None], ins.sum(), 0)); famv.append(np.full(ins.sum(), fam.get(fid) == "V"))
P = np.concatenate(samp) - lo; T = np.concatenate(tang); Fv = np.concatenate(famv)
ix = np.clip(np.floor(P).astype(int), 0, S - 1)   # x y z
zi, yi, xi = ix[:, 2], ix[:, 1], ix[:, 0]
from scipy.ndimage import maximum_filter
model = (c >= 128) & ((h >= 128) | (v >= 128)) & (maximum_filter(c, 3) == c)   # thin: the centre head's local maxima
dm = distance_transform_edt(~model)
poly = np.zeros_like(model); poly[zi, yi, xi] = True
dp = distance_transform_edt(~poly)
rec = (dm[zi, yi, xi] <= 2).mean(); prec = (dp[model] <= 2).mean() if model.any() else 0
md = d[zi, yi, xi]   # x y z
cosang = np.abs(np.sum(md * T, 1)); ang = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
seen = (h[zi, yi, xi] >= 128) | (v[zi, yi, xi] >= 128)
mv = v[zi, yi, xi] > h[zi, yi, xi]
agree = (mv[seen] == Fv[seen]).mean() if seen.any() else 0
print(f"box {Z0} {Y0} {X0} {S}^3: polylines {len(segs)} ({len(P)} samples, {Fv.mean():.0%} V); model centreline voxels {model.sum()}")
print(f"centreline recall {rec:.3f}  precision {prec:.3f} (2 vox)  |  direction error median {np.median(ang[seen]):.1f} deg, p90 {np.percentile(ang[seen], 90):.1f}  |  "
      f"H/V agreement {agree:.3f} (at {seen.mean():.0%} of samples the model sees a fibre)")
for fv, nm in ((False, "H"), (True, "V")):
    m = seen & (Fv == fv)
    if m.any(): print(f"  {nm}: samples {(Fv == fv).sum()}, recall {(dm[zi, yi, xi][Fv == fv] <= 2).mean():.3f}, direction median {np.median(ang[m]):.1f} deg, class agreement {(mv[m] == fv).mean():.3f}")
def panel(cts, hs, vs, sel, ax):
    lo_, hi_ = np.percentile(cts[cts > 0], [1, 99.5]) if (cts > 0).any() else (0, 255)
    g = np.clip((cts - lo_) / (hi_ - lo_ + 1e-6), 0, 1) * 200
    A = np.stack([g, g, g], -1); B = A * 0.55; B[..., 0] += hs * 0.45; B[..., 1] += vs * 0.45
    C = A.copy()
    for fv, col in ((False, (255, 230, 0)), (True, (0, 230, 255))):
        m = sel & (Fv == fv); C[ax[0][m], ax[1][m]] = col
    return np.concatenate([A, np.full((S, 6, 3), 255), B, np.full((S, 6, 3), 255), C], 1)
zm = S // 2; ym = S // 2
r1 = panel(ct[zm].astype(float), h[zm].astype(float), v[zm].astype(float), np.abs(P[:, 2] - zm) < 1.0, (yi, xi))
r2 = panel(ct[:, ym].astype(float), h[:, ym].astype(float), v[:, ym].astype(float), np.abs(P[:, 1] - ym) < 1.0, (zi, xi))
img = np.concatenate([r1, np.full((6, r1.shape[1], 3), 255), r2], 0).astype(np.uint8)
Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(png)
print(png)
