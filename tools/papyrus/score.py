"""score.py: "is the text legible" metric on the known Paris 4 passages (CErc 54 edition, cols -15..-1).
  python score.py MANIFEST [--readers DIR] [--json OUT] [--lines OUT.tsv]
MANIFEST: tsv lines "SEG RENDER SCALE [Y0 X0]": an ink render of that GP segment, ink bright; render px = (level0 px - (Y0,X0)) * SCALE,
level0 = the open-data label grid (nominal 2.4 um; the ds8 open-data maps are SCALE 0.125, our 9.6 um mesh-x5 grid 0.25).
Reports:
  CER   wildcard character error rate over the edition's visible letters (illegible traces and lacunae absorb freely), read by
        the fold reader that never saw that column (greedy CTC, no language model: visual evidence only)
  CERc  the same over certain (undotted) letters only
  lineacc  share of lines read with CER <= 0.25
  null  letters read per line on interline strips (half a line spacing off; should be ~0: hallucination check)
  F1    class-agnostic letter detection vs the open-data letter-shaped labels (2026-09-18) inside their supervision islands
Per-column numbers too. Lower CER = more legible. Raw scores only: no letters are written back to any render."""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import ptext, reader
from scipy import ndimage as ndi
import torch
torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2")))
R = os.environ.get("PAPYRUS_ROOT", "papyrus")

def letter_f1(img, scale, off, isl):
    """class-agnostic letter detection inside the labelled islands: Otsu-like threshold per island, components vs label letters"""
    tp = fp = fn = 0
    for I in isl:
        y0, x0, y1, x1 = I["bbox"]; a = [int((y0 - off[0]) * scale), int((x0 - off[1]) * scale), int((y1 - off[0]) * scale), int((x1 - off[1]) * scale)]
        if a[0] < 0 or a[1] < 0 or a[2] > img.shape[0] or a[3] > img.shape[1] or a[2] - a[0] < 4 or a[3] - a[1] < 4: continue
        sub = img[a[0]:a[2], a[1]:a[3]]; thr = max(np.percentile(sub, 70), sub.mean() + 0.5 * sub.std())
        m = ndi.binary_opening(sub > thr); lab, n = ndi.label(m, np.ones((3, 3)))
        det = [(s[0].start + a[0], s[1].start + a[1], s[0].stop + a[0], s[1].stop + a[1]) for s in ndi.find_objects(lab)]
        minarea = 0.15 * np.median([(c[2] - c[0]) * (c[3] - c[1]) for c in I["comps"]]) * scale * scale
        det = [d for d in det if (d[2] - d[0]) * (d[3] - d[1]) >= minarea]
        gt = [((c[0] - off[0]) * scale, (c[1] - off[1]) * scale, (c[2] - off[0]) * scale, (c[3] - off[1]) * scale) for c in I["comps"]]
        used = set()
        for g in gt:
            best, bj = 0, -1
            for j, d in enumerate(det):
                iy = max(0, min(g[2], d[2]) - max(g[0], d[0])); ix = max(0, min(g[3], d[3]) - max(g[1], d[1])); inter = iy * ix
                u = (g[2] - g[0]) * (g[3] - g[1]) + (d[2] - d[0]) * (d[3] - d[1]) - inter; iou = inter / max(u, 1e-9)
                if iou > best: best, bj = iou, j
            if best >= 0.2: tp += 1; used.add(bj)
            else: fn += 1
        fp += len(det) - len(used)
    return tp, fp, fn

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("--readers", default=f"{R}/models/reader-v0")
    ap.add_argument("--null", action="append", default=[], help="RENDER:SCALE:Y0:X0:Y1:X1 a blank / ink-free / verso region (level-0 px): letters read per strip there must be ~0")
    ap.add_argument("--json"); ap.add_argument("--lines"); A = ap.parse_args()
    lines = json.load(open(f"{R}/gt/lines.json")); isl = json.load(open(f"{R}/gt/isl/islands.json")); ms = reader.load_readers(A.readers)
    E = V = EC = NC = 0; nl = good = 0; nullc = 0; percol = {}; rows = []; TP = FP = FN = 0
    for ln in open(A.manifest):
        f = ln.split()
        if not f or f[0].startswith("#"): continue
        seg, path, scale = f[0], f[1], float(f[2]); off = (float(f[3]), float(f[4])) if len(f) > 4 else (0.0, 0.0)
        img = ptext.load(path); L = [l for l in lines if l["seg"] == seg]
        for l in L:
            pts = [[x - off[1], y - off[0]] for x, y in l["pts"]]
            s = ptext.strip(img, pts, l["x0"] - off[1], l["x1"] - off[1], l["sp"], scale, out_h=reader.H)
            xa, xb = max(l["x0"] - off[1], 0), min(l["x1"] - off[1], img.shape[1] / scale); ym = np.mean([p[1] for p in pts])
            if (xb - xa) < 0.7 * (l["x1"] - l["x0"]) or not (0 <= ym * scale < img.shape[0]): continue   # line mostly outside the render
            m = ms[reader.fold_of(l["col"])]; hyp, conf = reader.read(m, [s])[0]
            e, nv, nc = ptext.cer_line(hyp, l["tok"])
            # certain-only: drop dotted letters from the reference (treated as wildcards)
            tc = [[c, st if st != "u" else "t"] for c, st in l["tok"]]; ec, _, _ = ptext.cer_line(hyp, tc)
            ps = [[x, y + 0.5 * l["sp"]] for x, y in pts]
            nh, _ = reader.read(m, [ptext.strip(img, ps, l["x0"] - off[1], l["x1"] - off[1], l["sp"], scale, out_h=reader.H)])[0]
            E += e; V += nv; EC += ec; NC += nc; nl += 1; good += (e <= 0.25 * max(nv, 1)); nullc += len(nh)
            pc = percol.setdefault(l["col"], [0, 0]); pc[0] += e; pc[1] += nv
            rows.append((seg, l["col"], l["line"], nv, e, hyp, ptext.ref_string(l["tok"]), nh))
        tp, fp, fn = letter_f1(img, scale, off, isl.get(seg, [])); TP += tp; FP += fp; FN += fn
    nulls = []
    for spec in A.null:
        path, scale, y0, x0, y1, x1 = spec.rsplit(":", 5); scale = float(scale); y0, x0, y1, x1 = map(float, (y0, x0, y1, x1)); img = ptext.load(path)
        sp = 2800.0; n = k = 0
        for y in np.arange(y0 + sp / 2, y1 - sp / 2, sp):
            for xa in np.arange(x0, x1 - 3000, 3000):
                st = ptext.strip(img, [[xa, y], [xa + 3000, y]], xa, xa + 3000, sp, scale, out_h=reader.H)
                for m in ms: n += len(reader.read(m, [st])[0][0]); k += 1
        nulls.append(n / max(k, 1))
    P = TP / max(TP + FP, 1); Rc = TP / max(TP + FN, 1); F1 = 2 * P * Rc / max(P + Rc, 1e-9)
    res = {"CER": E / max(V, 1), "CERc": EC / max(NC, 1), "lineacc": good / max(nl, 1), "lines": nl, "letters": V, "null_per_line": nullc / max(nl, 1),
           "F1": F1, "null_regions": nulls, "P": P, "R": Rc, "percol": {c: v[0] / max(v[1], 1) for c, v in sorted(percol.items(), key=lambda kv: int(kv[0]))}}
    print(f"CER {res['CER']:.3f}  CERc {res['CERc']:.3f}  lineacc {res['lineacc']:.3f}  ({nl} lines, {V} letters)  null {res['null_per_line']:.2f}/line  "
          f"letterF1 {F1:.3f} (P {P:.3f} R {Rc:.3f})")
    if nulls: print("  null regions, letters per 3000-px strip: " + " ".join(f"{v:.2f}" for v in nulls))
    print("  per column CER: " + " ".join(f"{c}:{v:.2f}" for c, v in res["percol"].items()))
    if A.json: json.dump(res, open(A.json, "w"), indent=1)
    if A.lines:
        with open(A.lines, "w") as o:
            for r in rows: o.write("\t".join(map(str, r)) + "\n")

if __name__ == "__main__": main()
