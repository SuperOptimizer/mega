"""tierc.py RENDER COL OUT.png [--readers DIR] [--bank BANK.npz] [--um 9.6]: Tier C "diplomatic render" - a RECONSTRUCTION
for display and scholarship only (never training data for the prize model; content rule). Lines come from layout.py on the
render; each line is read by the fold reader that never saw column COL (reader output only: no edition text). Every decoded
letter is re-typeset at its CTC position from the hand's glyph bank (glyphs.py: per-class mean of confident ink crops) at the
line's letter height; opacity = the letter's posterior, letters below 0.6 are drawn faded with the runner-up class small above
them; stretches with no decoded letter (lacunae) stay blank. Also writes OUT.json (per line: x, y, letter, p, runner-up)."""
import sys, os, json, argparse, numpy as np, torch, cv2
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ptext, reader, layout
Image.MAX_IMAGE_PIXELS = None
def templates(bank):
    b = np.load(bank); T = {}
    for c in range(24):
        sel = (b["cls"] == c) & (b["conf"] > 0.5); lab = sel & (b["has_lab"] > 0)
        if lab.sum() >= 3: t = b["lab"][lab].astype(np.float32).mean(0) / 255                  # traced-letter masks: crisper
        elif sel.sum() >= 2: t = b["ink"][sel].astype(np.float32).mean(0) / 255
        else: continue
        lo = np.percentile(t, 75); t = np.clip((t - lo) / (t.max() - lo + 1e-6), 0, 1) ** 0.7
        u = np.abs(np.arange(t.shape[1]) - t.shape[1] / 2 + 0.5) / (t.shape[1] / 2); v = np.abs(np.arange(t.shape[0]) - t.shape[0] / 2 + 0.5) / (t.shape[0] / 2)
        T[c] = t * np.clip(1.6 - 1.6 * u, 0, 1)[None, :] * np.clip(1.4 - 1.4 * v, 0, 1)[:, None]     # taper: no tile edges
    return T
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("render"); ap.add_argument("col"); ap.add_argument("out"); ap.add_argument("--readers", default="models/reader-v2")
    ap.add_argument("--bank", default="glyphs/bank-v1.npz"); ap.add_argument("--um", type=float, default=9.6); A = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2")))
    img = ptext.load(A.render); H, W = img.shape
    m = reader.CRNN(); m.load_state_dict(torch.load(f"{A.readers}/fold{reader.fold_of(A.col)}.pt", map_location="cpu")); m.eval()
    T = templates(A.bank); mk, valid = layout.binarize(img); lay = layout.measure(layout.detect(mk, valid, um=A.um), mk, A.um)
    canvas = np.zeros((H, W), np.float32); faint = np.zeros((H, W), np.float32); notes = []; recs = []
    for c in lay["columns"]:
        if not c.get("text"): continue
        sp = c["spacing_px"]
        for L in c["lines"]:
            pts = L["pts"]; x0, x1 = c["x0"], c["x1"]; s_ = ptext.strip(img, pts, x0, x1, sp, 1.0, out_h=reader.H)
            Wp = s_.shape[1] + (-s_.shape[1]) % 4; X = torch.zeros(1, 1, reader.H, Wp); X[0, 0, :, :s_.shape[1]] = torch.from_numpy(s_)
            with torch.no_grad(): lp = m(X)[:, 0].exp().numpy()                  # [T, C]
            k = reader.H / (2 * 0.6 * sp); best = lp.argmax(1); prev = 0; p = np.array(pts)
            for t, b in enumerate(best):
                if b and b != prev:
                    q = lp[t].copy(); q[0] = 0; o = np.argsort(q)[::-1]; cls, pr = int(o[0]) - 1, float(lp[t, o[0]]); ru, pru = int(o[1]) - 1, float(lp[t, o[1]])
                    xr = x0 + (t * 4 + 2) / k; yr = float(np.interp(xr, p[:, 0], p[:, 1]))
                    recs.append({"x": xr, "y": yr, "ch": ptext.ALPHA[cls], "p": pr, "alt": ptext.ALPHA[ru], "p_alt": pru})
                    if cls in T:
                        g = cv2.resize(T[cls], (max(4, int(0.6 * sp)), max(8, int(1.2 * sp))), interpolation=cv2.INTER_LINEAR)
                        ya, xa = int(yr - g.shape[0] / 2), int(xr - g.shape[1] / 2)
                        if 0 <= ya and ya + g.shape[0] <= H and 0 <= xa and xa + g.shape[1] <= W:
                            tgt = canvas if pr >= 0.6 else faint; tgt[ya:ya + g.shape[0], xa:xa + g.shape[1]] = np.maximum(tgt[ya:ya + g.shape[0], xa:xa + g.shape[1]], g * pr)
                    if pr < 0.6: notes.append((xr, yr - 0.45 * sp, ptext.ALPHA[ru]))
                prev = b
    tan = np.array([236, 226, 200], np.float32); ink = np.array([20, 16, 12], np.float32); grey = np.array([150, 140, 120], np.float32)
    a = np.clip(canvas * 1.3, 0, 1)[..., None]; f = np.clip(faint * 1.3, 0, 1)[..., None] * 0.6
    rgb = tan * (1 - a) + ink * a; rgb = rgb * (1 - f) + grey * f; im = Image.fromarray(rgb.astype(np.uint8)); d = ImageDraw.Draw(im)
    try: fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(10, int(0.25 * np.median([c["spacing_px"] for c in lay["columns"] if c.get("text")] or [60]))))
    except Exception: fnt = None
    for x, y, ch in notes: d.text((x, y), ch, fill=(170, 60, 40), font=fnt)
    d.rectangle([0, 0, W, 60], fill=(120, 20, 20)); d.text((10, 10), "RECONSTRUCTION (reader suggestion re-typeset from the glyph bank; faded = uncertain, red = runner-up). Not a reading; display only.", fill=(255, 255, 255), font=fnt)
    im.save(A.out); json.dump(recs, open(os.path.splitext(A.out)[0] + ".json", "w"), ensure_ascii=False)
    print(len(recs), "letters,", sum(r["p"] < 0.6 for r in recs), "uncertain")
if __name__ == "__main__": main()
