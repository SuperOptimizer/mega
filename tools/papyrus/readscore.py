"""readscore.py MANIFEST [--json OUT] [--readers DIR] [--lm LM.pkl] [--null RENDER:SCALE:Y0:X0:Y1:X1]...: a reading-based
score for flattened 3D-ink outputs (e.g. mega2 S2 predictions rendered on a surface), next to AUC.
MANIFEST lines: "SEG RENDER SCALE Y0 X0 [COL]". Two kinds of rows:
 - PHerc.Paris.4 segments with edition columns (gt/colmap.tsv): the reference score, score.py's CER / CERc / lineacc / letter
   F1, plus everything below. (Readers and the 2.5D teachers saw Paris 4: these scores are optimistic, report as such.)
 - anything else (frag6, other scrolls: no transcription): REFERENCE-FREE legibility only -
     layout: text columns, lines, spacing cv, line contrast, straightness, letter height / stroke width (layout.py),
             quality() and flags();
     reading: letters decoded per line and per mm, mean letter confidence (max posterior), the fraction of confident letters
             (p >= 0.8), and the character LM's bits/char on the decoded text (DCLP 6-gram: low = Greek-like sequences;
             a plausibility signal, never a transcription);
     hallucination: letters read on inter-line strips (half a spacing off the lines) and in --null boxes (blank papyrus).
   Readers: all folds averaged (no fold saw a non-Paris-4 render). Compare arms on the same render box only.
Nothing here feeds training: it is an evaluation (content rule)."""
import sys, os, json, math, pickle, argparse, subprocess, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ptext, reader, layout, charlm
R = os.environ.get("PAPYRUS_ROOT", "papyrus")
def decode_avg(ms, s):
    W = s.shape[1] + (-s.shape[1]) % 4; X = torch.zeros(1, 1, reader.H, W); X[0, 0, :, :s.shape[1]] = torch.from_numpy(s)
    with torch.no_grad(): lp = torch.stack([m(X)[:, 0] for m in ms]).exp().mean(0)
    best = lp.argmax(-1).tolist(); conf = lp.max(-1).values.tolist(); out, cf, prev = [], [], 0
    for b, q in zip(best, conf):
        if b and b != prev: out.append(ptext.ALPHA[b - 1]); cf.append(q)
        prev = b
    return "".join(out), cf
def reffree(path, scale, y0, x0, ms, lm, um0=2.4):
    img = ptext.load(path); um = um0 / scale; mk, valid = layout.binarize(img)
    lay = layout.measure(layout.detect(mk, valid, um=um), mk, um); fl = layout.flags(lay); q = layout.quality(lay)
    cols = [c for c in lay["columns"] if c.get("text")]; nl = letters = 0; conf = []; bits = chars = 0; inter = 0; ninter = 0; mm = 0.0
    for c in cols:
        sp = c["spacing_px"]; ys = []
        for L in c["lines"]:
            s = ptext.strip(img, L["pts"], c["x0"], c["x1"], sp, 1.0, out_h=reader.H); t, cf = decode_avg(ms, s)
            nl += 1; letters += len(t); conf += cf; mm += (c["x1"] - c["x0"]) * um / 1000; ys.append(L["pts"])
            if lm and len(t) >= 3: bits -= lm.logp_line(t); chars += len(t) + 1
        for a, b in zip(ys[:-1], ys[1:]):                                   # inter-line strips: should read nothing
            pa, pb = np.array(a), np.array(b); xs = np.linspace(c["x0"], c["x1"], 8); mid = (np.interp(xs, pa[:, 0], pa[:, 1]) + np.interp(xs, pb[:, 0], pb[:, 1])) / 2
            s = ptext.strip(img, np.stack([xs, mid], 1).tolist(), c["x0"], c["x1"], sp, 1.0, out_h=reader.H); inter += len(decode_avg(ms, s)[0]); ninter += 1
    conf = np.array(conf) if conf else np.zeros(0)
    return {"text_columns": len(cols), "lines": nl, "quality": q, "flags": sum(len(v) for v in fl.values()) if isinstance(fl, dict) else len(fl),
            "spacing_cv": float(np.median([c["spacing_cv"] for c in cols if "spacing_cv" in c])) if cols else None,
            "line_contrast": float(np.median([c["line_contrast"] for c in cols])) if cols else None,
            "height_um": float(np.median([c["height_um"] for c in cols])) if cols else None, "stroke_um": float(np.median([c["stroke_um"] for c in cols])) if cols else None,
            "letters_per_line": letters / max(nl, 1), "letters_per_mm": letters / max(mm, 1e-9), "mean_conf": float(conf.mean()) if conf.size else None,
            "confident_frac": float((conf >= 0.8).mean()) if conf.size else None, "lm_bits_per_char": bits / chars if chars else None,
            "interline_letters_per_strip": inter / max(ninter, 1)}
def null_box(spec, ms):
    path, scale, y0, x0, y1, x1 = spec.rsplit(":", 5); scale = float(scale); y0, x0, y1, x1 = map(float, (y0, x0, y1, x1)); img = ptext.load(path)
    sp = 2800.0; n = k = 0
    for y in np.arange(y0 + sp / 2, y1 - sp / 2, sp):
        for xa in np.arange(x0, x1 - 3000, 3000):
            n += len(decode_avg(ms, ptext.strip(img, [[xa, y], [xa + 3000, y]], xa, xa + 3000, sp, scale, out_h=reader.H))[0]); k += 1
    return n / max(k, 1)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("--json", default=""); ap.add_argument("--readers", default=f"{R}/models/reader-v2")
    ap.add_argument("--lm", default=f"{R}/lm/wb6.pkl"); ap.add_argument("--null", action="append", default=[]); A = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2"))); ms = reader.load_readers(A.readers)
    sys.modules["__main__"].WB = charlm.WB                       # the LM was pickled from charlm run as __main__
    lm = pickle.load(open(A.lm, "rb")) if os.path.exists(A.lm) else None
    p4 = {l.split()[0] for l in open(f"{R}/gt/colmap.tsv") if l.strip()} if os.path.exists(f"{R}/gt/colmap.tsv") else set()
    rows = [l.split() for l in open(A.manifest) if l.strip() and not l.startswith("#")]; res = {"renders": [], "null": []}
    ref = [r for r in rows if r[0] in p4]
    if ref:                                                     # reference CER on Paris 4 rows (score.py, fold readers)
        tmp = A.manifest + ".p4.tsv"; open(tmp, "w").write("".join(" ".join(r[:5]) + "\n" for r in ref))
        out = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "score.py"), tmp, "--readers", A.readers, "--json", tmp + ".json"],
                             capture_output=True, text=True); print(out.stdout.strip()); res["paris4"] = json.load(open(tmp + ".json")) if os.path.exists(tmp + ".json") else None
    for r in rows:
        seg, path, scale, y0, x0 = r[0], r[1], float(r[2]), float(r[3]), float(r[4])
        m = reffree(path, scale, y0, x0, ms, lm); m.update(seg=seg, render=os.path.basename(path)); res["renders"].append(m)
        print(f"{seg} {os.path.basename(path)}: cols {m['text_columns']} lines {m['lines']} quality {m['quality']:.2f} contrast {m['line_contrast']} "
              f"letters/line {m['letters_per_line']:.1f} conf {m['mean_conf']} conf>=.8 {m['confident_frac']} LM {m['lm_bits_per_char']} bits/char "
              f"interline {m['interline_letters_per_strip']:.2f}", flush=True)
    for spec in A.null: v = null_box(spec, ms); res["null"].append({"box": os.path.basename(spec.split(":")[0]), "letters_per_strip": v}); print("null", spec.split(":")[0], f"{v:.2f}")
    if A.json: json.dump(res, open(A.json, "w"), indent=1)
if __name__ == "__main__": main()
