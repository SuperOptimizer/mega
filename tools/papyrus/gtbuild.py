"""gtbuild.py: known-passage GT. Maps the layout lines of the open-data ink maps (lay/<seg>.json, ds8 = 8 level-0 px per px) to
edition lines (gt/colmap.tsv: seg laycol edcol firstline [skip,..]) and writes gt/lines.json (desk-only: edition text).
  python gtbuild.py [--sheet DIR]   (contact sheets: each strip of the official map with its edition line, for checking)"""
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import ptext
R = os.environ.get("PAPYRUS_ROOT", "papyrus"); F = 8
ed = json.load(open(f"{R}/gt/edition.json")); lines = []
for ln in open(f"{R}/gt/colmap.tsv"):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.split(); seg, lc, col, first = f[0], int(f[1]), f[2], int(f[3]); skip = set(int(v) for v in f[4].split(",")) if len(f) > 4 else set()
    lay = json.load(open(f"{R}/lay/{seg}.json")); c = lay["columns"][lc]; n = first
    for i, L in enumerate(c["lines"]):
        if i in skip: continue
        if str(n) in ed[col]:
            lines.append({"seg": seg, "col": col, "line": n, "laycol": lc, "layline": i, "x0": c["x0"] * F, "x1": c["x1"] * F, "sp": c["spacing_px"] * F,
                          "pts": [[x * F, y * F] for x, y in L["pts"]], "tok": ed[col][str(n)]["tok"]})
        n += 1
json.dump(lines, open(f"{R}/gt/lines.json", "w"), ensure_ascii=False)
print(len(lines), "lines;", sum(1 for l in lines for t in l["tok"] if t[1] in "cu"), "visible letters")
if "--sheet" in sys.argv:
    from PIL import Image, ImageDraw, ImageFont
    out = sys.argv[sys.argv.index("--sheet") + 1]; os.makedirs(out, exist_ok=True); font = ImageFont.truetype(ptext.FONT, 22)
    by = {}
    for l in lines: by.setdefault((l["seg"], l["col"]), []).append(l)
    for (seg, col), L in by.items():
        img = ptext.load(f"{R}/src/od/{seg}-ink-ds8.jpg"); rows = []
        for l in L:
            s = ptext.strip(img, l["pts"], l["x0"], l["x1"], l["sp"], 1 / F, out_h=60)
            rows.append((l["line"], (s * 255).astype(np.uint8), ptext.ref_string(l["tok"])))
        W = max(r[1].shape[1] for r in rows) + 420; can = Image.new("L", (W, 64 * len(rows)), 255); d = ImageDraw.Draw(can)
        for k, (n, s, t) in enumerate(rows):
            can.paste(Image.fromarray(s), (0, 64 * k)); d.text((s.shape[1] + 10, 64 * k + 18), f"{n:2d} {t}", fill=0, font=font)
        can.save(f"{out}/{seg}_{col}.png")
