"""islands.py OUT LEVEL: word islands (connected supervision regions holding ink) of the open-data ink labels on the 8 Paris 4
GP segments; per island its bbox (level-0 px, 2.4 um) and its ink components left to right; contact sheets for reading."""
import sys, glob, json, os, zarr, numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
L = os.environ["PAPYRUS_LABELS"]; out, lev = sys.argv[1], int(sys.argv[2]); f = 2 ** lev
os.makedirs(out, exist_ok=True); R = {}
for s in sorted(glob.glob(L + "/*")):
    seg = s.split("/")[-1]; p = glob.glob(s + "/ink-labels/*/*/")[0]
    ink = np.asarray(zarr.open(p + "inklabels.zarr", mode="r")[str(lev)]) > 127; sup = np.asarray(zarr.open(p + "supervision.zarr", mode="r")[str(lev)]) > 0
    lab, n = ndi.label(sup); isl = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = (lab[sl] == k) & ink[sl]
        if m.sum() < 20: continue
        cl, nc = ndi.label(m, np.ones((3, 3)))
        comps = [[int(a.start + sl[0].start) * f, int(b.start + sl[1].start) * f, int(a.stop + sl[0].start) * f, int(b.stop + sl[1].start) * f, int((cl[a, b] == j).sum()) * f * f]
                 for j, (a, b) in enumerate(ndi.find_objects(cl), 1)]
        comps = sorted([c for c in comps if c[4] > 30 * f * f], key=lambda c: c[1])
        isl.append({"id": f"{seg}-{len(isl)}", "bbox": [sl[0].start * f, sl[1].start * f, sl[0].stop * f, sl[1].stop * f], "comps": comps})
    R[seg] = isl; print(seg, len(isl), sum(len(i["comps"]) for i in isl))
    # contact sheets: 30 islands per sheet, each scaled to 90 px tall
    for sh in range(0, len(isl), 30):
        tiles = []
        for i in isl[sh:sh + 30]:
            y0, x0, y1, x1 = (v // f for v in i["bbox"]); t = Image.fromarray(np.where(ink[y0:y1, x0:x1], 0, 255).astype(np.uint8))
            sc = 90 / t.height; t = t.resize((max(1, int(t.width * sc)), 90)); tiles.append((i["id"].split("-")[-1], t))
        W = 1400; x = y = 0; rows = []; canvas = Image.new("L", (W, 2000), 255); d = ImageDraw.Draw(canvas)
        for name, t in tiles:
            if x + t.width + 60 > W: x = 0; y += 120
            d.text((x, y + 40), name, fill=0); canvas.paste(t, (x + 30, y)); x += t.width + 60
        canvas.crop((0, 0, W, y + 120)).save(f"{out}/{seg}-sheet{sh // 30}.png")
json.dump(R, open(f"{out}/islands.json", "w"))
