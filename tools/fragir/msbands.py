"""fragir/msbands.py DST: scores PHerc0343P's 17 multispectral bands (dl.ash2txt fragments/PHerc0343P/multispectral, 420-1050 nm jpgs,
one camera setup) and their pairwise ratios against its ink labels, to pick the band that shows the ink best for the dense IR target.
The bands share one geometry, so a single transform puts all of them on the label canvas (DST/343P_*.png, from fragir/p343prep.py):
ECC homography of the 940 nm band to 343P_ir.png at 1/8 scale, then refined at 1/4. Scores on the canvas binned by 4 inside the mask
(eroded 60 um): AUC against inklabels, oriented so ink = high (reported as max(auc, 1 - auc) with the sign), for every band, every
ratio a / b, and the published 343P_ir.png at the same binning (its reference). Writes DST/msbands.json (sorted) and DST/ms/band_*.npy
(every band on the binned canvas, f16)."""
import json, os, subprocess, sys, urllib.parse
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import binary_erosion
Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]; M = D + "/ms"; os.makedirs(M, exist_ok=True)
U = "https://dl.ash2txt.org/fragments/PHerc0343P/multispectral/"
names = ["MB420VI_001", "MB450RB_002", "MB470LB_003", "MB505CN_004", "MB530GN_005", "MB560LI_006", "MB590AM_007", "MB615RO_008", "MB627RD_009",
         "MB655DR_010", "MB700IR_011", "MB730IR_012", "MB780IR_013", "MB850IR_014", "MB940IR_015", "M1050IR_016", "M1050IR_017"]
for n in names:
    p = f"{M}/{n}.jpg"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", p + ".part", U + urllib.parse.quote(f"PHerc.343Cass.24+{n}.jpg")], check=True); os.rename(p + ".part", p)
def chan(p):
    a = np.array(Image.open(p)); return a if a.ndim == 2 else (a[..., 3] if a[..., :3].max() == 0 else a[..., :3].max(-1))
IR = np.array(Image.open(D + "/343P_ir.png").convert("L"), np.float32); LB = chan(D + "/343P_inklabels.png") > 127; MK = chan(D + "/343P_mask.png") > 127
B = 4; h, w = IR.shape[0] // B, IR.shape[1] // B
bin_ = lambda a: a[:h * B, :w * B].reshape(h, B, w, B).mean((1, 3))
irb = bin_(IR); lb = bin_(LB.astype(np.float32)) > 0.5; mk = binary_erosion(bin_(MK.astype(np.float32)) > 0.5, iterations=int(np.ceil(60 / (2.215 * B))))
def ld(n): return cv2.imread(f"{M}/{n}.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
ref = ld("MB940IR_015")
def ecc(mov, fix, Hm, sc):
    a = cv2.resize(mov, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); b = cv2.resize(fix, (int(fix.shape[1] * sc * B), int(fix.shape[0] * sc * B)), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(a, (0, 0), 2); b = cv2.GaussianBlur(b, (0, 0), 2)
    S = np.diag([sc * B, sc * B, 1.0]); Hs = (S @ Hm @ np.linalg.inv(np.diag([sc, sc, 1.0]))).astype(np.float32)
    cc, Hs = cv2.findTransformECC(b, a, Hs, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    return np.linalg.inv(S) @ Hs @ np.diag([sc, sc, 1.0]), cc
# initial: scale the photo's extent onto the canvas's mask bounding box (same orientation assumed; ECC refines)
ys, xs = np.nonzero(MK[::8, ::8]); bb = np.array([xs.min(), ys.min(), xs.max(), ys.max()]) * 8 / B
g = ref > np.percentile(ref, 60) if np.median(ref) < 128 else ref < np.percentile(ref, 40)   # papyrus vs the light background
ys2, xs2 = np.nonzero(g[::8, ::8]); bm = np.array([xs2.min(), ys2.min(), xs2.max(), ys2.max()]) * 8
s0 = min((bb[2] - bb[0]) / (bm[2] - bm[0]), (bb[3] - bb[1]) / (bm[3] - bm[1]))
H0 = np.array([[s0, 0, bb[0] - s0 * bm[0]], [0, s0, bb[1] - s0 * bm[1]], [0, 0, 1]])   # photo px -> binned canvas px
best = None
for sc in (1 / 16, 1 / 8):
    try:
        H0, cc = ecc(ref, irb, H0, sc); best = cc; print(f"ECC at 1/{int(1 / sc)}: cc {cc:.3f}", flush=True)
    except cv2.error as e:
        print("ECC failed at", sc, e, flush=True)
def warp(a): return cv2.warpPerspective(a, H0.astype(np.float64), (w, h), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
y = lb[mk]; idx = np.random.default_rng(0).choice(len(y), min(len(y), 1_500_000), replace=False); y = y[idx]
def sc_(img):
    a = auc(img[mk][idx], y); return (round(max(a, 1 - a), 4), "+" if a >= 0.5 else "-")
bands = {}
for n in names:
    bw = warp(ld(n)); bands[n] = bw; np.save(f"{M}/band_{n}.npy", bw.astype(np.float16))
rows = [{"name": "published 343P_ir.png", "auc": sc_(irb)[0], "ink": sc_(irb)[1]}]
cc_ir = float(np.corrcoef(warp(ref)[mk], irb[mk])[0, 1]); print(f"940 nm band vs 343P_ir.png on the canvas: r {cc_ir:.3f}", flush=True)
for n in names: a, s = sc_(bands[n]); rows.append({"name": n, "auc": a, "ink": s})
for i, n in enumerate(names):
    for m in names[i + 1:]:
        r_ = np.log((bands[n] + 4) / (bands[m] + 4)); a, s = sc_(r_); rows.append({"name": f"{n}/{m}", "auc": a, "ink": s})
rows.sort(key=lambda r: -r["auc"])
json.dump({"ecc_cc": best, "band940_vs_ir_r": cc_ir, "rows": rows}, open(D + "/msbands.json", "w"), indent=1)
for r in rows[:15]: print(r)
print("published ir:", [r for r in rows if r["name"].startswith("published")][0])
