"""glyphs.py: a class-labelled glyph bank of the Paris 4 hand. Each fully legible known line is CTC force-aligned
(Viterbi) to the edition with the fold reader that never saw its column, which places every letter along the line; each
letter is then cropped from the ink map (and, where the open-data letter-shaped labels supervise it, from the label mask).
  python glyphs.py OUT.npz [--readers DIR] [--sheet DIR]
OUT.npz: ink [N,64,32] u8 (ink map crop, 1.2 line-spacings tall x 0.6 wide, centred on the letter), lab [N,64,32] u8 (label mask, 0 where
unsupervised), has_lab [N], cls [N] (index into ALPHA), conf [N] (mean posterior of the letter's frames), seg/col/line/x/y.
Uses: real-hand synthetic lines for the reader, letter-shaped ink for the synthetic painter, class-aware letter metrics."""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ptext, reader
from scipy import ndimage as ndi
R = os.environ.get("PAPYRUS_ROOT", "papyrus")

def viterbi(lp, tgt):
    """CTC forced alignment. lp [T,C] log-probs, tgt label ids. Returns per target position the list of frames emitting it."""
    T = lp.shape[0]; S = 2 * len(tgt) + 1; ext = [0] * S
    for i, t in enumerate(tgt): ext[2 * i + 1] = t
    D = np.full((T, S), -np.inf); P = np.zeros((T, S), np.int64)
    D[0, 0] = lp[0, 0]
    if S > 1: D[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            c = [(D[t - 1, s], s)]
            if s >= 1: c.append((D[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2]: c.append((D[t - 1, s - 2], s - 2))
            v, p = max(c); D[t, s] = v + lp[t, ext[s]]; P[t, s] = p
    s = S - 1 if D[T - 1, S - 1] >= D[T - 1, S - 2] else S - 2; path = [0] * T
    for t in range(T - 1, -1, -1): path[t] = s; s = P[t, s]
    fr = [[] for _ in tgt]
    for t, s in enumerate(path):
        if s % 2 == 1: fr[s // 2].append(t)
    return fr

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--readers", default=f"{R}/models/reader-v1"); ap.add_argument("--sheet")
    A = ap.parse_args(); torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2")))
    lines = json.load(open(f"{R}/gt/lines.json")); ms = reader.load_readers(A.readers); G = 64
    labroot = os.environ.get("PAPYRUS_LABELS"); labs = {}
    out = {k: [] for k in ("ink", "lab", "has_lab", "cls", "conf", "seg", "col", "line", "x", "y")}; imgs = {}
    for l in lines:
        tgt = reader.target(l["tok"])
        if tgt is None: continue
        seg = l["seg"]; p = f"{R}/src/od/{seg}-ink-ds8.jpg"
        if p not in imgs: imgs = {p: ptext.load(p)}
        img = imgs[p]; sp = l["sp"]; s = ptext.strip(img, l["pts"], l["x0"], l["x1"], sp, 0.125, out_h=reader.H)
        W = s.shape[1] + (-s.shape[1]) % 4; X = torch.zeros(1, 1, reader.H, W); X[0, 0, :, :s.shape[1]] = torch.from_numpy(s)
        with torch.no_grad(): lp = ms[reader.fold_of(l["col"])](X)[:, 0].numpy()
        fr = viterbi(lp, tgt); k = reader.H / (1.2 * sp)                 # strip px per level-0 px
        pts = np.array(l["pts"]); o = np.argsort(pts[:, 0])
        if labroot and seg not in labs:
            import zarr, glob
            d = glob.glob(f"{labroot}/{seg}/ink-labels/*/*/")[0]
            labs = {seg: (zarr.open(d + "inklabels.zarr", mode="r")["3"], zarr.open(d + "supervision.zarr", mode="r")["3"])}
        for c, f in zip(tgt, fr):
            if not f: continue
            xc = l["x0"] + (np.mean(f) * 4 + 2) / k; yc = float(np.interp(xc, pts[o, 0], pts[o, 1]))
            half = 0.6 * sp; ys = np.linspace(yc - half, yc + half, G); xs = np.linspace(xc - half / 2, xc + half / 2, G // 2)
            Y, Xg = np.meshgrid(ys, xs, indexing="ij")
            crop = ndi.map_coordinates(img, [Y * 0.125, Xg * 0.125], order=1)
            out["ink"].append((crop * 255).astype(np.uint8)); out["cls"].append(c - 1); out["conf"].append(float(np.exp(lp[f, c]).mean()))
            hl = 0
            if labroot:
                ink, sup = labs[seg]; y0, y1 = int((yc - half) / 8), int((yc + half) / 8) + 1; x0, x1 = int((xc - half / 2) / 8), int((xc + half / 2) / 8) + 1
                if y0 >= 0 and x0 >= 0 and y1 <= ink.shape[0] and x1 <= ink.shape[1]:
                    m = np.asarray(ink[y0:y1, x0:x1]); u = np.asarray(sup[y0:y1, x0:x1])
                    if u[u.shape[0] // 2, u.shape[1] // 2]:
                        lm = ndi.zoom(m.astype(np.float32), (G / m.shape[0], (G // 2) / m.shape[1]), order=1); hl = 1
                        out["lab"].append(np.clip(lm, 0, 255).astype(np.uint8))
            if not hl: out["lab"].append(np.zeros((G, G // 2), np.uint8))
            out["has_lab"].append(hl); out["seg"].append(seg); out["col"].append(l["col"]); out["line"].append(l["line"]); out["x"].append(xc); out["y"].append(yc)
    np.savez_compressed(A.out, **{k: np.array(v) for k, v in out.items()})
    cls = np.array(out["cls"]); print(len(cls), "glyphs,", int(np.sum(out["has_lab"])), "with label masks; per class:",
                                    " ".join(f"{ptext.ALPHA[i]}{int((cls == i).sum())}" for i in range(24)))
    if A.sheet:
        from PIL import Image
        os.makedirs(A.sheet, exist_ok=True); ink = np.array(out["ink"]); conf = np.array(out["conf"])
        for i in range(24):
            ix = np.where(cls == i)[0]; ix = ix[np.argsort(-conf[ix])][:40]
            if not len(ix): continue
            w = G // 2; can = np.zeros((2 * G, w * len(ix)), np.uint8); lab = np.array(out["lab"])
            for j, g in enumerate(ix): can[:G, j * w:(j + 1) * w] = ink[g]; can[G:, j * w:(j + 1) * w] = lab[g]
            Image.fromarray(can).save(f"{A.sheet}/{i:02d}.png")

if __name__ == "__main__": main()
