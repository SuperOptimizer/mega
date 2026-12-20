"""tiera.py RENDER SEGDIR SURFACE OUT_PREFIX [--um 9.6] [--vstep 5]: Tier A "geometry clean" of a flattened ink render.
No content prior: only the surface geometry, the scan under the surface and the line layout decide what is kept.
 - off-surface: mesh vertices missing (tifxyz -1).
 - sheet switch / fold: the mesh normal turns > NTURN degrees against its 5x5-vertex neighbourhood, or the vertex leaves the
   local quadric by > JUMP voxels (depth jump).
 - gap: the CT value on the surface (SURFACE, the render's own surface sample) is air-dark: a crack or the surface off the
   papyrus (below the PCT percentile of a 1 mm median), so ink read there is not on papyrus.
 - outside the layout: further than BAND (0.6) line spacings from a detected text line, or outside the text columns (layout.py).
Writes OUT_PREFIX-mask.png (0 keep, 1 off, 2 switch, 3 gap, 4 off-layout), OUT_PREFIX-clean.png (ink where kept, the background level elsewhere: the CER input),
OUT_PREFIX-show.png (RGB: ink as opacity on tan, flagged areas tinted by cause) and OUT_PREFIX.json (fractions)."""
import sys, os, json, argparse, numpy as np, tifffile, cv2
from scipy import ndimage as ndi
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import layout
Image.MAX_IMAGE_PIXELS = None
def geometry_flags(seg, nturn, jump):
    P = np.stack([tifffile.imread(f"{seg}/{c}.tif") for c in "xyz"], -1).astype(np.float32); valid = (P[..., 0] > 0)
    P[~valid] = np.nan
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0); n = np.cross(du, dv); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    nz = np.nan_to_num(n); nm = np.stack([ndi.uniform_filter(nz[..., i], 5) for i in range(3)], -1); nm /= np.linalg.norm(nm, axis=-1, keepdims=True) + 1e-9
    turn = np.degrees(np.arccos(np.clip((nz * nm).sum(-1), -1, 1)))
    # depth jump: distance along the normal to the mean of the 5x5 neighbours (a plane through them): bumps, steps, layer hops
    Pm = np.stack([ndi.uniform_filter(np.nan_to_num(P[..., i]), 5) / np.maximum(ndi.uniform_filter(valid.astype(np.float32), 5), 1e-6) for i in range(3)], -1)
    dev = np.abs(((np.nan_to_num(P) - Pm) * nm).sum(-1))
    sw = valid & ((turn > nturn) | (dev > jump)); sw = ndi.binary_dilation(sw, iterations=1)
    return valid, sw, turn, dev
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("render"); ap.add_argument("seg"); ap.add_argument("surface"); ap.add_argument("out")
    ap.add_argument("--um", type=float, default=9.6); ap.add_argument("--vstep", type=int, default=5); ap.add_argument("--nturn", type=float, default=25.0)
    ap.add_argument("--jump", type=float, default=2.0); ap.add_argument("--pct", type=float, default=2.0); ap.add_argument("--band", type=float, default=0.6); A = ap.parse_args()
    ink = np.asarray(Image.open(A.render).convert("L")).astype(np.float32) / 255; H, W = ink.shape
    valid, sw, turn, dev = geometry_flags(A.seg, A.nturn, A.jump)
    up = lambda a: cv2.resize(a.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    off = ~up(valid); swr = up(sw)
    srf = np.asarray(Image.open(A.surface).convert("L")).astype(np.float32); k = int(1000 / A.um) | 1
    med = cv2.medianBlur(srf.astype(np.uint8), min(k, 255)).astype(np.float32); rel = srf - med
    thr = np.percentile(rel[~off], A.pct); gap = ndi.binary_opening(rel < thr, iterations=2) & ~off
    lab, n = ndi.label(gap); sz = ndi.sum(gap, lab, range(1, n + 1))                  # cracks, not fibre speckle: > ~0.3 mm^2
    gap = np.isin(lab, np.where(sz > 0.3e6 / A.um ** 2)[0] + 1)
    # layout gate on the geometry-cleaned ink
    keep0 = ~(off | swr | gap); m, v = layout.binarize(ink * keep0, ~off)
    lay = layout.detect(m, ~off, um=A.um); lay = layout.measure(lay, m, A.um)
    band = np.zeros((H, W), bool)
    for c in lay["columns"]:
        if not c.get("text"): continue
        sp = c["spacing_px"]; x0, x1 = max(0, c["x0"] - int(0.3 * sp)), min(W, c["x1"] + int(0.3 * sp)); xs = np.arange(x0, x1)
        for L in c["lines"]:
            p = np.array(L["pts"]); yc = np.interp(xs, p[:, 0], p[:, 1])
            for xx, yy in zip(xs, yc): band[max(0, int(yy - A.band * sp)):int(yy + A.band * sp), xx] = True
    offlay = ~band & ~off
    code = np.zeros((H, W), np.uint8); code[offlay] = 4; code[gap] = 3; code[swr] = 2; code[off] = 1
    bg = float(np.median(ink[code == 0])) if (code == 0).any() else 0.0
    clean = np.where(code == 0, ink, bg)                     # flagged = "no evidence": the background level, not black
    Image.fromarray(code).save(A.out + "-mask.png"); Image.fromarray((clean * 255).astype(np.uint8)).save(A.out + "-clean.png")
    lo, hi = np.percentile(ink[code == 0], [60, 99.5]) if (code == 0).any() else (0, 1); a = np.clip((clean - lo) / (hi - lo + 1e-6), 0, 1)[..., None]
    tan = np.array([222, 205, 170], np.float32); inkc = np.array([25, 20, 15], np.float32); rgb = tan * (1 - a) + inkc * a
    tint = {1: (255, 255, 255), 2: (200, 60, 60), 3: (70, 110, 200), 4: (235, 228, 210)}
    for c_, t in tint.items(): sel = code == c_; rgb[sel] = 0.35 * rgb[sel] + 0.65 * np.array(t, np.float32)
    Image.fromarray(rgb.astype(np.uint8)).save(A.out + "-show.png")
    fr = {n: float((code == i).mean()) for i, n in ((0, "keep"), (1, "off"), (2, "switch"), (3, "gap"), (4, "off_layout"))}
    fr["text_columns"] = sum(1 for c in lay["columns"] if c.get("text")); fr["lines"] = sum(len(c["lines"]) for c in lay["columns"] if c.get("text"))
    json.dump(fr, open(A.out + ".json", "w")); print(json.dumps(fr))
if __name__ == "__main__": main()
