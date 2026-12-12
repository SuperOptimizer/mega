"""fragir/msbands.py DST: scores PHerc0343P's 17 multispectral bands (dl.ash2txt fragments/PHerc0343P/multispectral, 420-1050 nm jpgs,
one camera setup) and their pairwise ratios against its ink labels, to pick the band that shows the ink best for the dense IR target.
The bands share one geometry, so a single transform puts all of them on the label canvas (DST/343P_*.png, from fragir/p343prep.py):
the 940 nm band's fragment (a ~60 um/px wide shot) fitted to the canvas mask by rotation/flip, then ECC affine on 343P_ir.png. Scores on
the canvas binned to the photo's scale inside the mask (eroded 2 px): AUC against inklabels, oriented so ink = high (reported as max(auc, 1 - auc) with the sign), for every band, every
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
# the photos are wide shots (the fragment is ~500 px of 8176, ~60 um/px): everything is scored on the canvas binned to the photo's scale.
# Fragment mask in the 940 nm photo: the dark blob on the white paper sheet; rotation (every 5 deg) and flip by the mask IoU with the
# canvas mask, then an ECC affine refinement on intensity.
ref = cv2.imread(f"{M}/MB940IR_015.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
sm = cv2.GaussianBlur(ref, (0, 0), 4); paper = sm > np.percentile(sm, 70)
pp = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((101, 101), np.uint8)) > 0   # the sheet with the fragment's hole filled
blob = pp & ~paper
n_, lab_ = cv2.connectedComponents(blob.astype(np.uint8)); big = np.argmax(np.bincount(lab_.ravel())[1:]) + 1; blob = lab_ == big
ys, xs = np.nonzero(blob); c0 = np.array([ys.min(), xs.min()]) - 40; c1 = np.array([ys.max(), xs.max()]) + 41
fm = blob[c0[0]:c1[0], c0[1]:c1[1]]
area_ph = fm.sum()
B = 22
h, w = IR.shape[0] // B, IR.shape[1] // B
bin_ = lambda a: a[:h * B, :w * B].reshape(h, B, w, B).mean((1, 3))
irb = bin_(IR); lb = bin_(LB.astype(np.float32)) > 0.25; mkl = bin_(MK.astype(np.float32)) > 0.5; mk = binary_erosion(mkl, iterations=2)
_t = cv2.GaussianBlur(irb, (0, 0), 1.5); mkf = _t < 0.5 * (np.percentile(_t, 98) + np.median(_t[mkl]))   # the whole fragment in the IR
_n, _l = cv2.connectedComponents(mkf.astype(np.uint8)); mkf = _l == (np.argmax(np.bincount(_l.ravel())[1:]) + 1)
um_ph = 2.215 * B * np.sqrt(mkf.sum() / area_ph); print(f"photo: fragment {fm.shape}, ~{um_ph:.1f} um/px; canvas binned by {B}", flush=True)
def ld(n): return cv2.imread(f"{M}/{n}.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)[c0[0]:c1[0], c0[1]:c1[1]]
cy, cx = np.argwhere(mkf).mean(0); fy, fx = np.argwhere(fm).mean(0)
best = (-1, None)
for flip in (False, True):
    for ang in range(0, 360, 5):
        A = cv2.getRotationMatrix2D((float(fx), float(fy)), ang, um_ph / (2.215 * B)); A[:, 2] += [cx - fx, cy - fy]
        if flip: A = np.array([[-1, 0, 2 * cx], [0, 1, 0]]) @ np.vstack([A, [0, 0, 1]])
        m2 = cv2.warpAffine(fm.astype(np.uint8), A, (w, h)) > 0
        iou = (m2 & mkf).sum() / max((m2 | mkf).sum(), 1)
        if iou > best[0]: best = (iou, A.astype(np.float32), flip, ang)
print(f"mask fit: IoU {best[0]:.3f} at rotation {best[3]} flip {best[2]}", flush=True)
A = best[1]
try:   # the masks first (shape), then the intensities
    Ai = cv2.invertAffineTransform(A).astype(np.float32)
    _, Ai = cv2.findTransformECC(cv2.GaussianBlur(mkf.astype(np.float32), (0, 0), 3), cv2.GaussianBlur(fm.astype(np.float32), (0, 0), 3), Ai,
                                 cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6), None, 5)
    A = cv2.invertAffineTransform(Ai); m2 = cv2.warpAffine(fm.astype(np.uint8), A, (w, h)) > 0
    print(f"mask ECC: IoU {(m2 & mkf).sum() / max((m2 | mkf).sum(), 1):.3f}", flush=True)
except cv2.error:
    print("mask ECC failed", flush=True)
try:
    a = cv2.GaussianBlur(ld("MB940IR_015"), (0, 0), 1.5); b = cv2.GaussianBlur(irb, (0, 0), 1.5)
    Ai = cv2.invertAffineTransform(A).astype(np.float32)
    cc, Ai = cv2.findTransformECC(b, a, Ai, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6), mkf.astype(np.uint8), 5)
    A = cv2.invertAffineTransform(Ai); print(f"ECC affine: cc {cc:.3f}", flush=True)
except cv2.error as e:
    cc = None; print("ECC failed: the mask fit is used", flush=True)
H0 = np.vstack([A, [0, 0, 1]])
def warp(a): return cv2.warpAffine(a, A, (w, h), flags=cv2.INTER_LINEAR)
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
ref = ld("MB940IR_015")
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
json.dump({"um_per_px": um_ph, "bin": B, "mask_iou": float(best[0]), "ecc_cc": cc, "band940_vs_ir_r": cc_ir, "rows": rows}, open(D + "/msbands.json", "w"), indent=1)
for r in rows[:15]: print(r)
print("published ir:", [r for r in rows if r["name"].startswith("published")][0])
