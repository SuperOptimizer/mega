"""photoink.py META.jsonl OUTDIR [--limit N]: per APIS photo (apis.py), the scale (px/mm from the mm ruler under the
colour chart), the papyrus mask and an ink map (dark strokes against the local papyrus tone), written as OUTDIR/PN_K.npz
(ink u8 0-255 at 10 px/mm = 100 um/px, papyrus mask, px/mm) plus OUTDIR/index.jsonl. Content-agnostic: no reading."""
import sys, os, json, argparse, numpy as np, cv2
from scipy import ndimage as ndi
def ruler_pxmm(g):
    """px per mm from the mm ruler under the colour chart: in the bottom quarter, the 8-row band whose column profile has the
    strongest periodic ticks; the 1 mm period p0 (4-40 px) and then the 10 mm period (sub-px peak near 10 p0) / 10"""
    H, W = g.shape; best = (0.3, None, None)
    for y0 in range(int(H * 0.75), H - 8, 6):
        band = g[y0:y0 + 8].astype(np.float32).mean(0); d = band - ndi.uniform_filter1d(band, 61)
        if d.std() < 4: continue
        d = (d - d.mean()) / (d.std() + 1e-6); ac = np.fft.irfft(np.abs(np.fft.rfft(d, 2 * W)) ** 2)[:500] / W
        p = 4 + int(np.argmax(ac[4:41]))
        if p < 40 and ac[p] > best[0]: best = (ac[p], p, ac)
    if best[1] is None: return None
    p, ac = best[1], best[2]; lo, hi = int(9 * p), min(len(ac) - 2, int(11 * p) + 1)
    if hi <= lo: return float(p)
    k = lo + int(np.argmax(ac[lo:hi]))
    y1, y2, y3 = ac[k - 1], ac[k], ac[k + 1]; k = k + 0.5 * (y1 - y3) / (y1 - 2 * y2 + y3 - 1e-9)
    return float(k / 10)
def papyrus_mask(rgb, chart_top):
    """papyrus = far (Lab) from the backing colour (the median of the top rows and side columns above the chart), largest pieces"""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32); H, W = rgb.shape[:2]; t = max(8, H // 40)
    border = np.concatenate([lab[:t, :].reshape(-1, 3), lab[:chart_top, :t].reshape(-1, 3), lab[:chart_top, -t:].reshape(-1, 3)])
    bg = np.median(border, 0); spread = np.percentile(np.linalg.norm(border - bg, axis=1), 90)
    dist = np.linalg.norm(lab - bg, axis=2); ct = max(1, chart_top - 20)
    otsu, _ = cv2.threshold(np.clip(dist[:ct], 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = dist > max(10.0, 1.5 * spread, min(float(otsu), 30.0)); m[ct:] = False
    m = ndi.binary_opening(m, iterations=2); m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=6))
    lab_, n = ndi.label(m)
    if n == 0: return m
    sz = ndi.sum(m, lab_, range(1, n + 1)); keep = np.where(sz > 0.02 * sz.max())[0] + 1
    return np.isin(lab_, keep)
def chart_top(rgb):
    """top of the colour chart / ruler block at the bottom of the photo (H if none)"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); H = rgb.shape[0]; s = (hsv[..., 1] > 120).mean(1); dark = (hsv[..., 2] < 60).mean(1)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32); steps = (np.abs(np.diff(ndi.uniform_filter1d(g, 15, axis=1), axis=1)) > 25).mean(1)
    f = (s > 0.15) | (dark > 0.3) | (steps > 0.006)                                     # colour patches, black bar, grey-step edges
    top, gap = H, 0                                     # the block of chart rows reaching up from the bottom edge (gaps < 3% H)
    for y in range(H - 1, H // 2, -1):
        if f[y]: top, gap = y, 0
        else:
            gap += 1
            if (gap > 0.03 * H and top < H) or gap > 0.15 * H: break
    return max(0, top - 10)
def ink_map(rgb, pm, pxmm):
    """ink darkness relative to the local papyrus tone (median over ~3 mm), stroke-scale only, inside the papyrus"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32); k = int(3 * pxmm) | 1
    gm = np.where(pm, g, np.nan); bg = cv2.medianBlur(np.nan_to_num(gm, nan=float(np.nanmedian(gm))).clip(0, 255).astype(np.uint8), min(k, 255)).astype(np.float32)
    d = np.clip(bg - g, 0, None) * ndi.binary_erosion(pm, iterations=max(1, int(0.5 * pxmm)))
    sc = np.percentile(d[pm], 99.5) + 1e-6; return np.clip(d / sc, 0, 1)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("meta"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0); A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True); root = os.path.dirname(A.meta); idx = open(A.out + "/index.jsonl", "a"); n = 0
    for l in open(A.meta):
        r = json.loads(l)
        if not r.get("file") or os.path.exists(f"{A.out}/{r['pn']}_{r['k']}.npz"): continue
        rgb = cv2.cvtColor(cv2.imread(f"{root}/{r['file']}"), cv2.COLOR_BGR2RGB); g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pxmm = ruler_pxmm(g); ct = chart_top(rgb)
        rec = {"pn": r["pn"], "k": r["k"], "pxmm": pxmm, "chart_top": ct, "date1": r["meta"].get("apis_da1"), "date2": r["meta"].get("apis_da2"), "genre": r["meta"].get("apis_g"), "lines_cat": r["meta"].get("apis_li"), "size": r["meta"].get("apis_siz")}
        if pxmm is None or not (8 <= pxmm <= 60): rec["skip"] = "no ruler"; idx.write(json.dumps(rec) + "\n"); continue
        pm = papyrus_mask(rgb, ct)
        if pm.sum() < 100 * pxmm ** 2: rec["skip"] = "no papyrus found"; idx.write(json.dumps(rec) + "\n"); continue
        ink = ink_map(rgb, pm, pxmm); f = 10 / pxmm
        small = lambda a, interp: cv2.resize(a, (int(a.shape[1] * f), int(a.shape[0] * f)), interpolation=interp)
        inks = small((ink * 255).astype(np.uint8), cv2.INTER_AREA); pms = small(pm.astype(np.uint8), cv2.INTER_NEAREST)
        np.savez_compressed(f"{A.out}/{r['pn']}_{r['k']}.npz", ink=inks, papyrus=pms, pxmm=pxmm)
        rec.update(papyrus_cm2=float(pm.sum() / pxmm ** 2 / 100), ink_frac=float((ink[pm] > 0.35).mean()) if pm.any() else 0)
        idx.write(json.dumps(rec) + "\n"); idx.flush(); n += 1
        if A.limit and n >= A.limit: break
    print(n, "photos processed")
if __name__ == "__main__": main()
