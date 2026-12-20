"""layout.py: content-agnostic layout of a flattened ink render: text columns, text lines (polylines), and per-line / per-column
measurements: line spacing, straightness, slope, letter height, stroke width. Library (detect(), measure()) + CLI.

  python layout.py INK.png|.jpg|.tif [--um UM_PER_PX] [--invert] [--json OUT.json] [--overlay OUT.png]

The render is ink-bright (ink = high). --um: render pixel size (default 19.2, the open-data ds8 maps). All lengths are reported
in um so renders at any scale compare. Nothing here reads letters: it may be used as an ink-free / content-agnostic term."""
import sys, json, argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

def load(path, invert=False):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    a = np.asarray(Image.open(path).convert("F"), np.float32)
    a = (a - a.min()) / max(np.ptp(a), 1e-6)
    return 1 - a if invert else a

def binarize(a, valid=None):
    """ink mask: local-contrast threshold (ink well above its neighbourhood) inside the valid (scanned) area"""
    if valid is None: valid = ndi.binary_erosion(ndi.uniform_filter(a, 31) > 0.02, iterations=5)
    v = a[valid]
    if v.size == 0: return np.zeros_like(a, bool), valid
    mu = ndi.uniform_filter(a, 101); thr = np.percentile(v, 50) + 1.0 * v.std()
    return (a > np.maximum(thr, mu + 0.5 * v.std())) & valid, valid

def _spacing(prof, lo, hi):
    p = prof - prof.mean(); ac = np.correlate(p, p, "full")[len(p) - 1:]; ac /= max(ac[0], 1e-9)
    lo, hi = int(lo), min(int(hi), len(ac) - 1)
    if hi <= lo + 2: return None
    k = lo + int(np.argmax(ac[lo:hi])); return float(k) if ac[k] > 0.05 else None

def detect(ink, valid, um=19.2, spacing_um=(2500, 9000), colgap_um=1500):
    """columns and lines. ink: bool mask. Returns dict(columns=[{x0,x1,lines:[{pts:[[x,y]..]}]}], spacing_px)"""
    H, W = ink.shape
    rows_valid = valid.sum(0).astype(np.float32) + 1
    vprof = ndi.gaussian_filter1d(ink.sum(0) / rows_valid, colgap_um / um / 2)
    vthr = 0.35 * np.percentile(vprof[valid.any(0)], 90) if valid.any() else 0
    on = vprof > vthr
    on = ndi.binary_closing(on, np.ones(max(3, int(2000 / um))))  # gaps under ~2 mm are word spaces, not intercolumns
    lab, n = ndi.label(on); cols = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        x0, x1 = sl[0].start, sl[0].stop
        if (x1 - x0) * um < 8000: continue                    # narrower than ~8 mm: a sliver, not a column
        stack = [[x0, x1]]
        while stack:                                          # wider than ~100 mm: two columns over a faint intercolumn
            a, b = stack.pop()
            if (b - a) * um > 100000:
                m = a + int(0.2 * (b - a)) + int(np.argmin(vprof[a + int(0.2 * (b - a)):b - int(0.2 * (b - a))])); stack += [[a, m], [m, b]]
            else: cols.append([a, b])
    cols.sort()
    out = {"um": um, "columns": []}
    for x0, x1 in cols:
        sub = ink[:, x0:x1]; prof = ndi.gaussian_filter1d(sub.sum(1).astype(np.float32), 300 / um)
        sp = _spacing(prof, spacing_um[0] / um, spacing_um[1] / um)
        if sp is None: continue
        nstrip = max(2, int((x1 - x0) / (1.5 * sp))); edges = np.linspace(x0, x1, nstrip + 1).astype(int)
        strips = []
        for a, b in zip(edges[:-1], edges[1:]):
            pr = ndi.gaussian_filter1d(ink[:, a:b].sum(1).astype(np.float32), 0.15 * sp)
            pk, _ = find_peaks(pr, distance=0.6 * sp, height=0.25 * np.percentile(pr, 99), prominence=0.15 * np.percentile(pr, 99))
            strips.append(((a + b) / 2, pk))
        # link peaks strip to strip: start from the strip with most peaks, walk both ways (nearest within 0.35 sp)
        ref = int(np.argmax([len(p) for _, p in strips])); lines = [[(strips[ref][0], float(y))] for y in strips[ref][1]]
        for order in (range(ref + 1, len(strips)), range(ref - 1, -1, -1)):
            for i in order:
                xc, pk = strips[i]
                for L in lines:
                    yp = L[-1][1] if order.step == 1 else L[0][1]
                    if len(pk) == 0: continue
                    j = int(np.argmin(np.abs(pk - yp)))
                    if abs(pk[j] - yp) < 0.35 * sp:
                        (L.append if order.step == 1 else (lambda p: L.insert(0, p)))((xc, float(pk[j])))
        lines = sorted([L for L in lines if len(L) >= max(2, nstrip // 2)], key=lambda L: np.mean([p[1] for p in L]))
        out["columns"].append({"x0": int(x0), "x1": int(x1), "spacing_px": sp, "lines": [{"pts": [[float(x), float(y)] for x, y in L]} for L in lines]})
    return out

def measure(lay, ink, um):
    """per line: slope (deg), straightness (rms residual of a line fit, um), letter height (um: FWHM of the ink profile across
    the line), stroke width (um: 2x median distance-transform on the ink's ridge); per column: spacing mean/cv, convergence
    (change of spacing left->right, um/mm), plus flags"""
    dt = ndi.distance_transform_edt(ink)
    ridge = ink & (dt >= ndi.maximum_filter(dt, 3))
    for c in lay["columns"]:
        sp = c["spacing_px"]; ys_l, ys_r = [], []
        for L in c["lines"]:
            p = np.array(L["pts"]); x, y = p[:, 0], p[:, 1]
            k, b = np.polyfit(x, y, 1) if len(p) > 1 else (0.0, y[0])
            L["slope_deg"] = float(np.degrees(np.arctan(k))); L["straight_um"] = float(np.sqrt(np.mean((y - (k * x + b)) ** 2)) * um)
            ys_l.append(k * c["x0"] + b); ys_r.append(k * c["x1"] + b)
            band = []
            for xx, yy in p:
                xa, xb = int(max(xx - sp * 0.75, c["x0"])), int(min(xx + sp * 0.75, c["x1"]))
                ya, yb = int(max(yy - sp * 0.5, 0)), int(min(yy + sp * 0.5, ink.shape[0]))
                band.append(ink[ya:yb, xa:xb].sum(1))
            n = min(len(q) for q in band); prof = np.sum([q[:n] for q in band], 0).astype(np.float32)
            half = prof.max() / 2 if prof.max() > 0 else 1; above = np.where(prof >= half)[0]
            L["height_um"] = float((above[-1] - above[0] + 1) * um) if len(above) else 0.0
            ya, yb = int(max(np.min(y) - sp * 0.4, 0)), int(min(np.max(y) + sp * 0.4, ink.shape[0]))
            r = ridge[ya:yb, c["x0"]:c["x1"]]; d = dt[ya:yb, c["x0"]:c["x1"]][r]
            L["stroke_um"] = float(2 * np.median(d) * um) if d.size else 0.0
        gl = np.diff(ys_l); gr = np.diff(ys_r)
        c["n_lines"] = len(c["lines"])
        if len(gl):
            g = (gl + gr) / 2
            c["spacing_um"] = float(np.median(g) * um); c["spacing_cv"] = float(np.std(g) / max(np.mean(g), 1e-9))
            c["converge_um_per_mm"] = float(np.median(gr - gl) * um / ((c["x1"] - c["x0"]) * um / 1000))
            c["max_gap_ratio"] = float(np.max(g) / max(np.median(g), 1e-9))
        # line contrast: ink on the lines vs between them (text ~0.6-0.9; blank papyrus / noise ~0); text = a confident column
        prof = ndi.gaussian_filter1d(ink[:, c["x0"]:c["x1"]].mean(1).astype(np.float32), 0.1 * sp)
        ym = [float(np.mean([p[1] for p in L["pts"]])) for L in c["lines"]]
        if len(ym) >= 2:
            on = np.array([prof[int(y)] for y in ym]); off = np.array([prof[int((a + b) / 2)] for a, b in zip(ym[:-1], ym[1:])])
            c["line_contrast"] = float(1 - np.median(off) / max(np.median(on), 1e-9))
        else: c["line_contrast"] = 0.0
        c["text"] = bool(len(c["lines"]) >= 3 and c.get("spacing_cv", 9) < 0.25 and c["line_contrast"] > 0.3)
        c["slope_sd_deg"] = float(np.std([L["slope_deg"] for L in c["lines"]])) if c["lines"] else 0.0
        c["straight_um"] = float(np.median([L["straight_um"] for L in c["lines"]])) if c["lines"] else 0.0
        c["height_um"] = float(np.median([L["height_um"] for L in c["lines"]])) if c["lines"] else 0.0
        c["stroke_um"] = float(np.median([L["stroke_um"] for L in c["lines"]])) if c["lines"] else 0.0
    return lay

def flags(lay, cv_max=0.12, conv_max=6.0, bend_frac=0.08, jump_frac=0.3, slope_sd_max=1.5):
    """content-agnostic warnings per text column (a render that reads as text but whose layout is implausible):
      spacing_cv  uneven line spacing (> cv_max)          converge  lines converge/diverge across the column (> conv_max um/mm)
      bend        a line's rms bend > bend_frac x spacing  jump      a line steps by > jump_frac x spacing between strips
                                                                     (sheet switch / fold)
      gap         one line gap > 1.6x the median (a skipped or doubled wrap)     slope  line slopes disagree (> slope_sd_max deg)
    Returns [(col index, kind, detail)]. On the open-data Paris 4 maps good columns raise none."""
    out = []
    for i, c in enumerate(lay["columns"]):
        if not c.get("text"): continue
        sp = c["spacing_px"]; um = lay["um"]
        if c.get("spacing_cv", 0) > cv_max: out.append((i, "spacing_cv", round(c["spacing_cv"], 3)))
        if abs(c.get("converge_um_per_mm", 0)) > conv_max: out.append((i, "converge", round(c["converge_um_per_mm"], 1)))
        if c.get("max_gap_ratio", 1) > 1.6: out.append((i, "gap", round(c["max_gap_ratio"], 2)))
        if c.get("slope_sd_deg", 0) > slope_sd_max: out.append((i, "slope", round(c["slope_sd_deg"], 2)))
        for j, L in enumerate(c["lines"]):
            if L.get("straight_um", 0) > bend_frac * sp * um: out.append((i, "bend", (j, round(L["straight_um"]))))
            y = [p[1] for p in L["pts"]]
            if len(y) > 2:
                d = np.abs(np.diff(y)) - np.median(np.abs(np.diff(y)))
                if d.max() > jump_frac * sp: out.append((i, "jump", (j, int(np.argmax(d)))))
    return out

def quality(lay):
    """one content-agnostic number per render for comparing surface offsets / charts on the same region (higher = more
    text-like layout): mean over text columns of line_contrast x (1 - min(1, spacing_cv / 0.25)), times the text-column share"""
    cs = lay["columns"]; tc = [c for c in cs if c.get("text")]
    if not tc: return 0.0
    q = [c["line_contrast"] * (1 - min(1.0, c.get("spacing_cv", 1) / 0.25)) for c in tc]
    return float(np.mean(q) * len(tc) / max(len(cs), 1))

def overlay(a, lay, path):
    from PIL import Image, ImageDraw
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB"); d = ImageDraw.Draw(im)
    for c in lay["columns"]:
        d.rectangle([c["x0"], 0, c["x1"], im.height - 1], outline=(0, 160, 255), width=6)
        for i, L in enumerate(c["lines"]):
            d.line([tuple(p) for p in L["pts"]], fill=(255, 60, 60), width=5); d.text((c["x0"] - 40, L["pts"][0][1]), str(i), fill=(255, 255, 0))
    im.save(path)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("--um", type=float, default=19.2); ap.add_argument("--invert", action="store_true")
    ap.add_argument("--json"); ap.add_argument("--overlay"); A = ap.parse_args()
    a = load(A.img, A.invert); ink, valid = binarize(a); lay = measure(detect(ink, valid, A.um), ink, A.um)
    for i, c in enumerate(lay["columns"]):
        print(f"col {i}: x {c['x0']}-{c['x1']} lines {c['n_lines']} spacing {c.get('spacing_um', 0):.0f}um cv {c.get('spacing_cv', 0):.3f} "
              f"conv {c.get('converge_um_per_mm', 0):+.1f}um/mm slope_sd {c['slope_sd_deg']:.2f} straight {c['straight_um']:.0f}um "
              f"height {c['height_um']:.0f}um stroke {c['stroke_um']:.0f}um contrast {c['line_contrast']:.2f} text {c['text']}")
    print("quality", round(quality(lay), 3), "flags", flags(lay))
    if A.json: json.dump(lay, open(A.json, "w"))
    if A.overlay: overlay(a, lay, A.overlay)

if __name__ == "__main__": main()
