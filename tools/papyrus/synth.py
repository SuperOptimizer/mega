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
_bank = {}
def glyph_bank(path, cols=None):
    """the glyph bank (glyphs.py) restricted to letters from COLS (a reader fold's training columns: no held-out glyph)"""
    key = (path, tuple(sorted(cols)) if cols else None)
    if key not in _bank:
        b = np.load(path); keep = np.ones(len(b["cls"]), bool) if cols is None else np.isin(b["col"], list(cols))
        keep &= b["conf"] > 0.3
        ink, cls = b["ink"][keep].astype(np.float32) / 255, b["cls"][keep]
        _bank[key] = (ink, {c: np.where(cls == c)[0] for c in range(24)})
    return _bank[key]

def strip_glyphs(rng, bank, H=48):
    """a line of real Paris 4 ink-map glyphs spelling a DCLP line: glyph crops (1.2 spacings tall, 0.6 wide) resized to H,
    flat-topped window across each letter, max-composited at Paris 4 letter advances (median 0.55 spacing)"""
    ink, by = bank; L = corpus()
    for _ in range(20):
        txt = L[rng.integers(len(L))]
        if all(len(by[ALPHA_IDX[c]]) for c in txt): break
    else: return strip(rng, H)
    gw = H // 2; adv = H / 1.2; xs = []; x = gw / 2
    for c in txt: xs.append(x); x += float(np.clip(rng.normal(0.55, 0.1), 0.35, 0.85)) * adv
    W = int(x + gw); can = np.zeros((H, W), np.float32)
    u = np.abs(np.arange(gw) - gw / 2 + 0.5) / adv; win = np.where(u < 0.2, 1.0, np.exp(-((u - 0.2) / 0.06) ** 2)).astype(np.float32)
    for c, xc in zip(txt, xs):
        g = ink[by[ALPHA_IDX[c]][rng.integers(len(by[ALPHA_IDX[c]]))]]; m = np.median(g); g = np.clip((g - m) / max(1 - m, 1e-3), 0, 1)
        g = ndi.zoom(g, (H / g.shape[0], gw / g.shape[1]), order=1)[:H, :gw] * win[None, :]
        x0 = int(xc - gw / 2); can[:, x0:x0 + gw] = np.maximum(can[:, x0:x0 + gw], g[:, :can[:, x0:x0 + gw].shape[1]])
    bg = ndi.gaussian_filter(rng.random((H, W)) < 0.01, 0.8) * rng.uniform(0.2, 0.8)       # fill the windows' gaps with speckle
    base = rng.uniform(0.05, 0.25)
    return np.clip(base + (1 - base) * np.maximum(can, bg.astype(np.float32)) + rng.normal(0, 0.03, can.shape), 0, 1).astype(np.float32), txt

ALPHA_IDX = {c: i for i, c in enumerate("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")}

if __name__ == "__main__":
    rng = np.random.default_rng(0); n = int(sys.argv[1]); S = [strip(rng) for _ in range(n)]
    W = max(s.shape[1] for s, _ in S); can = np.zeros((52 * n, W), np.float32)
    for k, (s, t) in enumerate(S): can[52 * k:52 * k + 48, :s.shape[1]] = s; print(t)
    Image.fromarray((can * 255).astype(np.uint8)).save(sys.argv[2])
