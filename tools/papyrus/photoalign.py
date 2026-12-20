"""photoalign.py INKDIR TEXT.json OUT.json: pair the text lines photolayout.py found on APIS photos with the lines of the
published text (ddbtext.py) of the same side, for a photo-domain reader (CTC on line pairs) and, through it, forced-aligned
labelled glyphs. Per photo: the detected lines (text columns, left to right, top to bottom) with their ink extent, and the
text part(s) of the photographed side; a monotone DP matches detected line i to text line j with cost
|log(ink length / advance) - log(n letters)| (advance = the photo's median letter advance, fitted), skips cost SKIP.
Pairs with cost < MAXC are kept. The text only labels training strips; nothing textual reaches the prize model."""
import sys, os, json, argparse, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import layout
SKIP, MAXC = 0.6, 0.35
def extent(m, pts, sp, cx0=None, cx1=None):
    """first and last ink column within +-0.35 spacing of the line"""
    p = np.array(pts); xs = np.arange(m.shape[1]); yc = np.interp(xs, p[:, 0], p[:, 1])
    on = np.zeros(m.shape[1], bool)
    a0 = int(min(p[0, 0], cx0 if cx0 is not None else p[0, 0]) - sp); a1 = int(max(p[-1, 0], cx1 if cx1 is not None else p[-1, 0]) + sp)
    for x in range(a0, a1):                                # the whole column (+1 spacing): lines often start before the first strip
        if 0 <= x < m.shape[1]:
            a, b = int(max(0, yc[x] - 0.35 * sp)), int(min(m.shape[0], yc[x] + 0.35 * sp)); on[x] = m[a:b, x].sum() >= 2
    on = ndi.binary_closing(on, np.ones(int(1.5 * sp)))
    lab, n = ndi.label(on)
    if not n: return None
    sz = ndi.sum(on, lab, range(1, n + 1)); keep = np.where(sz >= 0.3 * sp)[0] + 1; xs_on = np.where(np.isin(lab, keep))[0]
    return (int(xs_on.min()), int(xs_on.max())) if len(xs_on) else None
def side_parts(parts, side):
    s = (side or "").lower()[:1]
    pick = [k for k in parts if k.lower().startswith(s) and s in "rv"] if s else []
    if not pick: pick = [k for k in parts if not k.lower().startswith("v")] if s == "r" else list(parts)
    return [l for k in pick for l in parts[k]]
def dp(lens, nch, sp):
    """monotone alignment of detected lengths (px) to text lengths (letters), advance fitted by a grid over plausible values"""
    best = None
    for adv in np.exp(np.linspace(np.log(0.2 * sp), np.log(0.8 * sp), 40)):     # letter advance 0.2-0.8 line spacings
        n, m = len(lens), len(nch); D = np.full((n + 1, m + 1), np.inf); D[0, :] = np.arange(m + 1) * SKIP * 0.2; D[:, 0] = np.arange(n + 1) * SKIP
        B = np.zeros((n + 1, m + 1), np.int8)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                c = abs(np.log(lens[i - 1] / adv) - np.log(max(nch[j - 1], 1)))
                opts = (D[i - 1, j - 1] + c, D[i - 1, j] + SKIP, D[i, j - 1] + SKIP * 0.2)
                B[i, j] = int(np.argmin(opts)); D[i, j] = opts[B[i, j]]
        j = int(np.argmin(D[n])); tot = D[n, j] + (m - j) * SKIP * 0.2; i = n; pairs = []
        while i > 0 and j > 0:
            if B[i, j] == 0: pairs.append((i - 1, j - 1, abs(np.log(lens[i - 1] / adv) - np.log(max(nch[j - 1], 1))))); i, j = i - 1, j - 1
            elif B[i, j] == 1: i -= 1
            else: j -= 1
        score = tot / max(len(pairs), 1) - 0.05 * len(pairs)
        if best is None or score < best[0]: best = (score, adv, pairs[::-1])
    return best
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inkdir"); ap.add_argument("text"); ap.add_argument("out"); A = ap.parse_args()
    T = json.load(open(A.text)); out = []; nphoto = 0
    for l in open(A.inkdir + "/layout.jsonl"):
        r = json.loads(l); t = T.get(str(r["pn"]))
        cols = [c for c in r["columns"] if c["text"]]
        if not t or not cols or r.get("orient_ambiguous"): continue        # upside-down unknown: wait for the photo reader
        z = np.load(f"{A.inkdir}/{r['pn']}_{r['k']}.npz"); tn = r.get("turn", 0); ink = np.rot90(z["ink"], tn).astype(np.float32) / 255; valid = ndi.binary_erosion(np.rot90(z["papyrus"], tn) > 0, iterations=3)
        m, _ = layout.binarize(ink, valid); det = []
        for c in sorted(cols, key=lambda c: c["x0"]):
            for L in c["lines"]:
                e = extent(m, L["pts"], c["spacing_px"], c["x0"], c["x1"])
                if e and e[1] - e[0] > c["spacing_px"]: det.append((L["pts"], e, c["spacing_px"]))
        txt = side_parts(t["parts"], r.get("side")); nch = [len(x) for x in txt]
        if len(det) < 2 or len(txt) < 2: continue
        sc, adv, pairs = dp([d[1][1] - d[1][0] for d in det], nch, float(np.median([d[2] for d in det]))); good = [p for p in pairs if p[2] < MAXC]
        nphoto += bool(good)
        for i, j, c in good:
            pts, e, sp = det[i]
            out.append({"pn": r["pn"], "k": r["k"], "turn": r.get("turn", 0), "date1": r["date1"], "pts": pts, "x0": e[0] - 0.2 * sp, "x1": e[1] + 0.2 * sp, "sp": sp, "adv_px": float(adv), "cost": float(c), "tok": txt[j]})
    json.dump(out, open(A.out, "w"), ensure_ascii=False); print(nphoto, "photos,", len(out), "line pairs,", sum(len(o["tok"]) for o in out), "letters")
if __name__ == "__main__": main()
