"""ptext.py: shared helpers for the papyrus text tools: render loading at a known scale, line-strip sampling along a polyline,
Leiden-token strings, and the wildcard CER. Coordinates in the GT are label level-0 pixels of the segment (nominal 2.4 um)."""
import json, numpy as np
from scipy import ndimage as ndi
ALPHA = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"; IDX = {c: i + 1 for i, c in enumerate(ALPHA)}   # CTC blank = 0
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

def load(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    if path.endswith(".npy"): a = np.load(path).astype(np.float32)
    else: a = np.asarray(Image.open(path).convert("F"), np.float32)
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

def strip(img, pts, x0, x1, sp, scale, out_h=48, pad=0.6):
    """straightened strip of a text line. pts/x0/x1/sp in level-0 px; scale = render px per level-0 px.
    Height = 2*pad*sp, resampled to out_h rows; width keeps the aspect."""
    p = np.asarray(pts, np.float64); o = np.argsort(p[:, 0]); px, py = p[o, 0], p[o, 1]
    h0 = 2 * pad * sp; s = out_h / h0                                    # output px per level-0 px
    W = max(8, int((x1 - x0) * s)); xs = x0 + (np.arange(W) + 0.5) / s
    if len(px) > 1:
        k, b = np.polyfit(px, py, 1); yc = np.interp(xs, px, py, left=np.nan, right=np.nan)
        yc = np.where(np.isnan(yc), k * xs + b, yc)
    else: yc = np.full(W, py[0])
    dy = (np.arange(out_h) + 0.5) / s - h0 / 2
    Y = (yc[None, :] + dy[:, None]) * scale; X = np.broadcast_to(xs[None, :] * scale, Y.shape)
    return ndi.map_coordinates(img, [Y, X], order=1, mode="constant", cval=0).astype(np.float32)

def visible(tok):
    """the line's reference as a list of (char, kind): kind 'c'/'u' letters, '*' a wildcard run (traces / lost)"""
    out = []
    for ch, st in tok:
        if st in "cu": out.append((ch, st))
        elif not out or out[-1][1] != "*": out.append(("*", "*"))
    return out

def cer_line(hyp, tok):
    """wildcard edit distance: hypothesis string vs Leiden tokens. A wildcard run (illegible traces, lacunae) absorbs any
    hypothesis characters at no cost; every visible letter costs 1 to miss or misread; hypothesis letters outside wildcards
    cost 1 (insertions). Returns (errors, n_visible, n_certain_errors, n_certain)"""
    ref = visible(tok); n, m = len(ref), len(hyp)
    INF = 10 ** 9; D = np.full((n + 1, m + 1), INF, np.int64); D[0, :] = np.arange(m + 1); D[0, 0] = 0
    for i in range(1, n + 1):
        ch, k = ref[i - 1]
        for j in range(m + 1):
            if k == "*":
                D[i, j] = min(D[i - 1, j], D[i, j - 1] if j else INF)     # absorb hyp chars for free
            else:
                best = D[i - 1, j] + 1
                if j: best = min(best, D[i, j - 1] + 1, D[i - 1, j - 1] + (hyp[j - 1] != ch))
                D[i, j] = best
    nv = sum(1 for _, k in ref if k != "*"); nc = sum(1 for _, k in ref if k == "c")
    return int(D[n, m]), nv, nc

def ref_string(tok, wild="·"):
    return "".join(ch if st in "cu" else wild for ch, st in tok)
