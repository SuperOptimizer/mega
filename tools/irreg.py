"""irreg.py FRAGDIR: how well a fragment's published IR sits on its CT surface canvas, from the one structure both show sharply at 9 um:
the fragment's outline. The CT side: where the surface map (result.ppm, segmented from the CT) exists; the IR side: the papyrus in
the IR photo (Otsu threshold against its background). Both on the canvas grid (3.24 um px), binned by 4 (12.96 um).
Reports the IoU at the published alignment, the shift (+-40 binned px) that maximises it, and the chamfer distances between the two
outlines (median / p90 um, at the published alignment and per 512 px tile's own best shift) into FRAGDIR/irreg.json; --png writes
irreg_outline.png (CT outline red, IR outline green). The outline is a lower bound on the interior residual's quality: the ink's
own CT signal is too weak at 9 um to register on (irtarget.py)."""
import json, sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, binary_opening, binary_closing, label

Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]; PNG = "--png" in sys.argv; BIN = 4; PX = 3.24 * BIN
with open(D + "/result.ppm", "rb") as f:
    hdr = {}
    while True:
        ln = f.readline().decode().strip()
        if ln == "<>": break
        k, v = ln.split(":", 1); hdr[k.strip()] = v.strip()
    W, H, dim = int(hdr["width"]), int(hdr["height"]), int(hdr["dim"])
    ppm = np.memmap(f, np.float64, "r", offset=f.tell(), shape=(H, W, dim))
    ct = np.asarray(ppm[::BIN, ::BIN, 0]) != 0
ir = np.array(Image.open(D + "/ir.png").convert("L"), np.float32)[::BIN, ::BIN]
h, w = min(ct.shape[0], ir.shape[0]), min(ct.shape[1], ir.shape[1])
ct, ir = ct[:h, :w], ir[:h, :w]
# Otsu on the IR: papyrus is the class nearer the image's median inside the CT region
hist, edges = np.histogram(ir, 256, (0, 256)); p = hist / hist.sum(); c = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
sb = (mu[-1] * c - mu) ** 2 / np.maximum(c * (1 - c), 1e-12); t = int(np.argmax(sb))
inside = np.median(ir[ct])
pap = (ir <= t) if inside <= t else (ir > t)
pap = binary_closing(binary_opening(pap, iterations=2), iterations=2)
lab, n = label(pap)
if n > 1:   # the components that touch the CT region
    keep = np.unique(lab[ct & pap]); keep = keep[keep > 0]; pap = np.isin(lab, keep)
def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))
def shifted(a, dy, dx):
    o = np.zeros_like(a); ys, xs = slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0))
    yd, xd = slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0)); o[ys, xs] = a[yd, xd]; return o
R = 40
best = (iou(ct, pap), 0, 0)
for dy in range(-R, R + 1, 2):
    for dx in range(-R, R + 1, 2):
        v = iou(ct, shifted(pap, dy, dx))
        if v > best[0]: best = (v, dy, dx)
for dy in range(best[1] - 2, best[1] + 3):
    for dx in range(best[2] - 2, best[2] + 3):
        v = iou(ct, shifted(pap, dy, dx))
        if v > best[0]: best = (v, dy, dx)
def outline(a): return a & ~binary_erosion(a)
oc, oi = outline(ct), outline(pap)
di = distance_transform_edt(~oi)
d0 = di[oc] * PX
res = {"iou_published": round(iou(ct, pap), 4), "iou_best": round(best[0], 4), "best_shift_um": [round(best[1] * PX, 1), round(best[2] * PX, 1)],
       "outline_chamfer_um_median": round(float(np.median(d0)), 1), "outline_chamfer_um_p90": round(float(np.percentile(d0, 90)), 1)}
# per tile: its own best shift of the IR outline against the CT outline (where both have outline)
T = 512 // BIN * 4 // 4
sh_t = []
for a in range(0, h - T + 1, T):
    for b in range(0, w - T + 1, T):
        if oc[a:a + T, b:b + T].sum() < 50 or oi[a:a + T, b:b + T].sum() < 50: continue
        bt = (1e9, 0, 0)
        for dy in range(-12, 13):
            for dx in range(-12, 13):
                s_ = shifted(oi, dy, dx)[a:a + T, b:b + T]
                if s_.sum() < 50: continue
                dd = distance_transform_edt(~s_)[oc[a:a + T, b:b + T]].mean()
                if dd < bt[0]: bt = (dd, dy, dx)
        sh_t.append(np.hypot(bt[1], bt[2]) * PX)
if sh_t:
    res["tiles"] = len(sh_t); res["tile_shift_um_median"] = round(float(np.median(sh_t)), 1); res["tile_shift_um_p90"] = round(float(np.percentile(sh_t, 90)), 1)
json.dump(res, open(D + "/irreg.json", "w"), indent=1)
print(D, json.dumps(res))
if PNG:
    rgb = np.zeros((h, w, 3), np.uint8); rgb[..., 0] = oc * 255; rgb[..., 1] = oi * 255; rgb[..., 2] = (ct & pap) * 40
    Image.fromarray(rgb).save(D + "/irreg_outline.png")
