"""photofibre.py INKDIR [--out fibre.jsonl]: per APIS photo, the fibre direction(s) of the papyrus surface (structure tensor
of the photo at 50 um/px on papyrus away from ink: orientation histogram, its two main peaks and their strength) and the
writing direction (median line slope from photolayout.py), so the angle between writing and the top fibre layer by side
(recto: along the fibres; verso: across) becomes a prior / check for flattened sheets. Content-agnostic."""
import sys, os, json, argparse, numpy as np, cv2
from scipy import ndimage as ndi
def fibre_hist(g, mask, sigma=2.0, rho=6.0):
    """orientation (deg, 0 = horizontal fibres, mod 180) histogram weighted by coherence*energy, 2-degree bins"""
    gx = ndi.sobel(g, 1); gy = ndi.sobel(g, 0)
    Jxx, Jyy, Jxy = (ndi.gaussian_filter(a, rho) for a in (gx * gx, gy * gy, gx * gy))
    tr = Jxx + Jyy; det = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2); coh = det / (tr + 1e-6)
    th = (np.degrees(0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)) + 90) % 180      # gradient dir + 90 = structure (fibre) dir
    w = (coh * np.sqrt(tr))[mask]; h, _ = np.histogram(th[mask], bins=90, range=(0, 180), weights=w)
    return h / max(h.sum(), 1e-9)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inkdir"); ap.add_argument("--out", default="fibre.jsonl"); A = ap.parse_args()
    lay = {(r["pn"], r["k"]): r for r in map(json.loads, open(A.inkdir + "/layout.jsonl"))}
    meta = {(r["pn"], r["k"]): r for r in map(json.loads, open(os.path.join(os.path.dirname(A.inkdir.rstrip("/")), "apis", "meta.jsonl")))}
    out = open(f"{A.inkdir}/{A.out}", "w")
    for key, r in lay.items():
        z = np.load(f"{A.inkdir}/{key[0]}_{key[1]}.npz"); px = float(z["pxmm"]); m = meta[key]
        img = cv2.imread(os.path.join(os.path.dirname(A.inkdir.rstrip("/")), "apis", m["file"]), cv2.IMREAD_GRAYSCALE)
        f = 20 / px; g = cv2.resize(img, (int(img.shape[1] * f), int(img.shape[0] * f)), interpolation=cv2.INTER_AREA).astype(np.float32)
        pm = cv2.resize(z["papyrus"], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ink = cv2.resize(z["ink"], (g.shape[1], g.shape[0])) > 60
        mask = ndi.binary_erosion(pm, iterations=20) & ~ndi.binary_dilation(ink, iterations=6)
        if mask.sum() < 2000: continue
        h = fibre_hist(g, mask); hs = ndi.gaussian_filter1d(h, 1.5, mode="wrap"); p1 = int(np.argmax(hs))
        d = np.abs(((np.arange(90) - p1) + 45) % 90 - 45); h2 = np.where(d > 15, hs, 0); p2 = int(np.argmax(h2))
        sl = [L["slope_deg"] for c in r["columns"] if c["text"] for L in c["lines"] if L.get("slope_deg") is not None]
        rec = {"pn": key[0], "k": key[1], "side": r.get("side"), "fibre1_deg": 2 * p1 + 1, "fibre1_w": float(hs[p1] * 90), "fibre2_deg": 2 * p2 + 1, "fibre2_w": float(h2[p2] * 90),
               "write_deg": float(np.median(sl)) if sl else None}
        if sl: rec["write_vs_fibre1_deg"] = float(((rec["write_deg"] % 180) - rec["fibre1_deg"] + 90) % 180 - 90)
        out.write(json.dumps(rec) + "\n")
if __name__ == "__main__": main()
