"""compose.py LETTERS_CLS.npz OUTDIR [--n 200] [--seed 0] [--spell]: true-scale letter-shaped synthetic ink blocks for the
synthetic-ink painter: 3-5 lines of one scroll's own traced letters (lettermasks.py; letterclf.py apply for the class guesses).
Default: letters in random order (shapes and layout real, text not: the class guesses are ~75% right, held-out Paris 4 traced
letters, and too few letters are confident for many classes). --spell: DCLP Greek (PHerc.Paris.4 excluded) spelled with
letters of class confidence > 0.8 (any allowed scroll's when the scroll lacks a class). Letter height = that scroll's median traced letter height; line spacing 1.75-2.05x
letter height and letter advance as on Paris 4 (layout.py / glyphs.py measurements). PHerc.Paris.4 shapes are never used.
Writes shards OUTDIR/blocks-2.4um-NNN.npz and OUTDIR/blocks-9.362um-NNN.npz (--shard blocks each): masks (object array, u8 0/255), text (lines joined by '|'),
scroll, letter_h_px, line_sp_px, um."""
import sys, os, argparse, numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import synth
A_ = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
EXCLUDE_SEG = ("w029",)                     # PHerc1667 w029: harness items (pherc1667-w029-b*)
EXCLUDE_SCROLL = ("PHercParis4", "PHerc0814")   # Paris 4: eval; 0814 (46527): harness
def flush(out, d, shard):
    """write the blocks so far as d/blocks-UMum-NNN.npz (shards keep memory bounded: a 2.4 um block is ~100 Mpx) and empty out"""
    for u, o in out.items():
        if not o["masks"]: continue
        Mo = np.empty(len(o["masks"]), object); Mo[:] = o["masks"]
        np.savez_compressed(f"{d}/blocks-{u}um-{shard:03d}.npz", masks=Mo, **{k: np.array(v) for k, v in o.items() if k != "masks"})
        for v in o.values(): v.clear()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("letters"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--spell", action="store_true"); ap.add_argument("--shard", type=int, default=25)
    A = ap.parse_args(); rng = np.random.default_rng(A.seed); L = dict(np.load(A.letters, allow_pickle=True)); os.makedirs(A.out, exist_ok=True)
    ok = ((L["p"] > 0.8) | (not A.spell)) & ~np.isin(L["scroll"], EXCLUDE_SCROLL) & np.array([not any(e in s for e in EXCLUDE_SEG) for s in L["seg"]])
    def letterlike(m):
        """a traced letter, not a stray line or speck: strokes 6-35% of the height thick, filling >= 12% of the box"""
        m = m > 0; ys, xs = np.where(m)
        if len(ys) < 50: return False
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; h = m.shape[0]; dt = ndi.distance_transform_edt(m)
        th = 2 * np.percentile(dt[m], 90); return 0.06 <= th / h <= 0.35 and m.mean() >= 0.12 and m.shape[1] / h <= 1.6
    ok &= np.array([letterlike(x) for x in L["masks"]])
    print("letter-like and allowed:", int(ok.sum()), "of", len(ok), flush=True)
    scrolls = sorted(set(L["scroll"][ok])); lines = synth.corpus()
    by = {s: {c: [i for i in np.where(ok & (L["scroll"] == s) & (L["cls"] == c))[0]] for c in range(24)} for s in scrolls}
    pool = {c: list(np.where(ok & (L["cls"] == c))[0]) for c in range(24)}
    out = {u: {k: [] for k in ("masks", "text", "scroll", "letter_h_px", "line_sp_px", "um", "text_reliable")} for u in (2.4, 9.362)}
    w = np.array([sum(len(v) for v in by[s].values()) for s in scrolls], float); shard = 0
    for b in range(A.n):
        s = scrolls[rng.choice(len(scrolls), p=w / w.sum())]; avail = {c for c in range(24) if by[s][c]}
        hs = np.median([L["h_um"][i] for c in avail for i in by[s][c]]) / 2.4      # letter height, 2.4 um px
        sp = hs * rng.uniform(1.75, 2.05); nl = int(rng.integers(3, 6)); txt = []; picks = []
        allv = [i for c in range(24) for i in by[s][c]]
        while len(txt) < nl and not A.spell:
            idx = [allv[j] for j in rng.integers(len(allv), size=int(rng.integers(6, 13)))]; txt.append("".join(A_[L["cls"][i]] for i in idx)); picks.append(idx)
        while len(txt) < nl:
            t = lines[rng.integers(len(lines))]
            k = int(rng.integers(6, 13)); o = int(rng.integers(0, max(1, len(t) - k))); t = t[o:o + k]
            if len(t) >= 5 and all(pool[A_.index(ch)] for ch in t): txt.append(t)
        rows = []
        for r, t in enumerate(txt):
            glyphs = []
            for q, ch in enumerate(t):
                if picks: i = picks[r][q]
                else:
                    c = A_.index(ch); src = by[s][c] if by[s][c] else pool[c]       # the scroll's own letter, else any allowed scroll's
                    i = src[rng.integers(len(src))]
                m = L["masks"][i] > 0
                ys_, xs_ = np.where(m); m = m[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
                k = hs * rng.normal(1, 0.06) / m.shape[0]; g = cv2.resize(m.astype(np.uint8) * 255, (max(1, int(m.shape[1] * k)), max(1, int(m.shape[0] * k))), interpolation=cv2.INTER_LINEAR)
                pad = int(0.2 * max(g.shape)); g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                R = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), rng.normal(0, 3), 1.0)
                glyphs.append(cv2.warpAffine(g, R, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR) > 127)
            x = 0; parts = []
            for g in glyphs:
                ys, xs = np.where(g); g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; parts.append((x, g)); x += g.shape[1] + hs * rng.uniform(0.15, 0.4)
            rows.append((int(x), parts))
        W = max(r[0] for r in rows) + int(hs); H = int(sp * (nl - 1) + 2 * hs); M = np.zeros((H, W), bool)
        for k, (_, parts) in enumerate(rows):
            base = hs * 0.5 + k * sp + rng.normal(0, 0.05 * hs)
            for x, g in parts:
                y0 = int(base + hs / 2 - g.shape[0] + rng.normal(0, 0.05 * hs)); y0 = max(0, min(y0, H - g.shape[0])); x0 = int(x + hs * 0.5)
                M[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] |= g[:, :W - x0]
        for u, f in ((2.4, 1.0), (9.362, 2.4 / 9.362)):
            m = M if f == 1 else cv2.resize(M.astype(np.uint8) * 255, (int(M.shape[1] * f), int(M.shape[0] * f)), interpolation=cv2.INTER_AREA) > 127
            o = out[u]; o["masks"].append((m * 255).astype(np.uint8)); o["text"].append("|".join(txt)); o.setdefault("text_reliable", []).append(bool(A.spell)); o["scroll"].append(s)
            o["letter_h_px"].append(hs * f); o["line_sp_px"].append(sp * f); o["um"].append(u)
        if b % 50 == 0: print(b, s, M.shape, txt, flush=True)
        if len(out[2.4]["masks"]) == A.shard: flush(out, A.out, shard); shard += 1
    flush(out, A.out, shard)
    print("scrolls:", {s: int((np.array(out[2.4]["scroll"]) == s).sum()) for s in scrolls})
if __name__ == "__main__": main()
