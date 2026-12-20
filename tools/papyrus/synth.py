"""synth.py: synthetic Herculaneum-like text-line strips for reader pretraining. Text = DCLP lines (CC BY 3.0, PHerc.Paris.4
excluded), glyphs = system Greek fonts with the bookhand's forms (lunate epsilon/sigma, uncial omega), degraded like an ink
map (thick blobby strokes, dropouts, speckle, blur, warp). Neighbour lines above/below as in the real strips.
  python synth.py N OUT.png   (a contact sheet, to look at)"""
import sys, os, glob, random, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
FORMS = {"Ε": "Є", "Σ": "Ϲ", "Ω": "ω"}       # bookhand shapes; the label stays the capital
FONTS = [f for f in sorted(glob.glob("/usr/share/fonts/truetype/*/*.ttf")) if any(k in f for k in ("DejaVuSans.", "DejaVuSans-Bold", "DejaVuSerif.", "NotoSans-Regular", "NotoSans-Bold", "NotoSerif-Regular", "LiberationSans-Regular", "LiberationSerif-Regular", "Ubuntu-R", "Ubuntu-M"))]
def _has(f, chars="ЄϹωΑΩ"):
    from fontTools.ttLib import TTFont
    cm = TTFont(f, lazy=True).getBestCmap(); return all(ord(c) in cm for c in chars)
FONTS = [f for f in FONTS if _has(f)]
_lines = None
def corpus(path=os.path.join(os.environ.get("PAPYRUS_ROOT", "papyrus"), "lm/dclp-all.txt")):
    global _lines
    if _lines is None:
        L = [l.strip() for l in open(path) if 8 <= len(l.strip()) <= 26]
        _lines = L
    return _lines
def render_line(txt, font, h, track, rng):
    """white glyphs on black, cap height ~h px; returns array"""
    f = ImageFont.truetype(font, int(h * 1.45)); w = int(len(txt) * h * 1.3 + 20); im = Image.new("L", (w, int(h * 2.6)), 0); d = ImageDraw.Draw(im); x = 5
    for ch in txt:
        g = FORMS.get(ch, ch) if rng.random() < 0.9 else ch
        d.text((x, int(h * 0.3) + rng.integers(-1, 2)), g, fill=255, font=f); x += f.getlength(g) + track * h + rng.normal(0, 0.05 * h)
    a = np.asarray(im, np.float32)[:, :int(x) + 5] / 255; return a
def strip(rng, H=48):
    """(strip [H,W] float32, label string)"""
    L = corpus(); txt = L[rng.integers(len(L))]
    font = FONTS[rng.integers(len(FONTS))]; cap = rng.uniform(13, 19); track = rng.uniform(0.0, 0.35)
    sp = cap / rng.uniform(0.34, 0.44)                      # line spacing / cap height as on Paris 4 (~0.4)
    rows = [render_line(t, font, cap * 2, track, rng) for t in (L[rng.integers(len(L))], txt, L[rng.integers(len(L))])]
    rows = [ndi.zoom(r, 0.5, order=1) for r in rows]        # supersampled x2
    W = max(r.shape[1] for r in rows); Hc = int(sp * 3 + rows[0].shape[0]); can = np.zeros((Hc, W), np.float32)
    for k, r in enumerate(rows):
        y = int(k * sp); can[y:y + r.shape[0], :r.shape[1]] = np.maximum(can[y:y + r.shape[0], :r.shape[1]], r)
    yc = int(sp + rows[1].shape[0] * 0.5); half = int(0.6 * sp)
    a = can[max(0, yc - half):yc + half]
    # strokes: ink-map blobs: dilate, random dropouts, blur, warp
    a = ndi.grey_dilation(a, size=(int(rng.integers(2, 5)),) * 2)
    if rng.random() < 0.8:
        holes = ndi.gaussian_filter(rng.random(a.shape), rng.uniform(1, 3)); a = a * (holes > np.quantile(holes, rng.uniform(0.0, 0.35)))
    a = ndi.gaussian_filter(a, rng.uniform(0.4, 1.6))
    xs = np.arange(a.shape[1]); dy = rng.uniform(0, 2.5) * np.sin(xs / rng.uniform(20, 80) + rng.uniform(0, 6))
    Y, X = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32); a = ndi.map_coordinates(a, [Y + dy[None, :], X], order=1)
    a = ndi.zoom(a, (H / a.shape[0], H / a.shape[0] * rng.uniform(0.85, 1.15)), order=1)
    spk = (rng.random(a.shape) < rng.uniform(0.0, 0.02)).astype(np.float32); spk = ndi.gaussian_filter(ndi.grey_dilation(spk, size=(2, 2)), 0.7)
    a = a * rng.uniform(0.5, 1.0) + spk * rng.uniform(0.3, 1.0) + rng.normal(0, rng.uniform(0.0, 0.12), a.shape) + rng.uniform(0, 0.15)
    a = np.clip(a, 0, 1).astype(np.float32)
    if rng.random() < 0.4:                                  # partial lines (lacunae, edges): keep a random window, label = its letters?
        pass                                                # not done: label stays exact only for whole lines
    return a, txt
if __name__ == "__main__":
    rng = np.random.default_rng(0); n = int(sys.argv[1]); S = [strip(rng) for _ in range(n)]
    W = max(s.shape[1] for s, _ in S); can = np.zeros((52 * n, W), np.float32)
    for k, (s, t) in enumerate(S): can[52 * k:52 * k + 48, :s.shape[1]] = s; print(t)
    Image.fromarray((can * 255).astype(np.uint8)).save(sys.argv[2])
