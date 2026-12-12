"""fragir/applywarp.py FRAGDIR [POINTS.json]: the IR alignment from the editor's control points (tools/fragir/edit.html; default
FRAGDIR/edit/points.json) applied to the full-resolution IR: the same thin-plate spline (CT canvas px -> IR canvas px, the editor's
smoothing), evaluated on a 16 px lattice of the canvas and interpolated, resamples FRAGDIR/ir.png into FRAGDIR/ir_warp.png (the
published ir.png is kept). Then `IRT_IR=ir_warp.png tools/irtarget.py FRAGDIR` builds the targets from it. Prints the pairs'
offsets and leave-one-out residuals (um) and writes them to FRAGDIR/warp.json."""
import json, sys
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1].rstrip("/"); PJ = json.load(open(sys.argv[2] if len(sys.argv) > 2 else D + "/edit/points.json"))
st, gum = PJ["step"], PJ["grid_um"]; um = gum / st; lam = PJ.get("smoothing", 1.0)
ct = np.array([p["ct"] for p in PJ["pairs"]], np.float64) * st; ir = np.array([p["ir"] for p in PJ["pairs"]], np.float64) * st
IR = np.array(Image.open(D + "/ir.png").convert("L"), np.float32); H, W = IR.shape
sc = 1 / max(W / st, H / st) / st   # = the editor's 1/max(grid W, H), in canvas px
def U(r2): return np.where(r2 > 0, 0.5 * r2 * np.log(np.maximum(r2, 1e-300)), 0)
def fit(c, r):
    n = len(c)
    if n < 3: t = (r - c).mean(0) if n else np.zeros(2); return ("t", t)
    cs = c * sc; K = U(((cs[:, None] - cs[None]) ** 2).sum(-1)) + np.eye(n) * (10 ** lam * 1e-4 if lam > 0 else 0)
    P = np.c_[np.ones(n), cs]; A = np.block([[K, P], [P.T, np.zeros((3, 3))]]); b = np.r_[r - c, np.zeros((3, 2))]
    return ("tps", cs, np.linalg.solve(A, b))
def ev(T, y, x):
    if T[0] == "t": return np.broadcast_to(T[1], y.shape + (2,)).copy()
    _, cs, w = T; q = np.stack([y, x], -1) * sc; n = len(cs)
    d = w[n] + q[..., :1] * w[n + 1] + q[..., 1:] * w[n + 2]
    for i in range(n): d = d + U(((q - cs[i]) ** 2).sum(-1))[..., None] * w[i]
    return d
T = fit(ct, ir)
off = np.hypot(*(ir - ct).T) * um
loo = [float(np.hypot(*(ct[i] + ev(fit(np.delete(ct, i, 0), np.delete(ir, i, 0)), ct[i:i + 1, 0], ct[i:i + 1, 1])[0] - ir[i])) * um) for i in range(len(ct))] if len(ct) >= 4 else []
G = 16; ly, lx = np.meshgrid(np.arange(0, H + G, G, dtype=np.float64), np.arange(0, W + G, G, dtype=np.float64), indexing="ij")
Dl = ev(T, ly, lx)
yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
out = np.empty_like(IR)
for y0 in range(0, H, 2048):   # by row bands
    y1 = min(y0 + 2048, H); gy, gx = yy[y0:y1] / G, xx[y0:y1] / G
    dy = map_coordinates(Dl[..., 0], [gy, gx], order=1, mode="nearest"); dx = map_coordinates(Dl[..., 1], [gy, gx], order=1, mode="nearest")
    out[y0:y1] = map_coordinates(IR, [yy[y0:y1] + dy, xx[y0:y1] + dx], order=1, mode="nearest")
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(D + "/ir_warp.png")
res = {"pairs": len(ct), "offset_um_median": round(float(np.median(off)), 1) if len(off) else None,
       "offset_um_p90": round(float(np.percentile(off, 90)), 1) if len(off) else None,
       "loo_um_median": round(float(np.median(loo)), 1) if loo else None, "loo_um_p90": round(float(np.percentile(loo, 90)), 1) if loo else None,
       "smoothing": lam, "points": sys.argv[2] if len(sys.argv) > 2 else D + "/edit/points.json"}
json.dump(res, open(D + "/warp.json", "w"), indent=1); print(D + "/ir_warp.png", json.dumps(res))
