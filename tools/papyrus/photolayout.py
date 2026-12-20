"""photolayout.py INKDIR [--overlay N]: layout.py on every photo ink map of photoink.py (100 um/px): per text column the
line spacing, letter height, stroke width, slope spread, line straightness and column width, with the catalogue date and
genre -> INKDIR/layout.jsonl. Columns touching the papyrus edge are marked truncated (width is a lower bound). Layout only."""
import sys, os, json, argparse, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import layout
UM = 100.0
def run(z):
    ink = z["ink"].astype(np.float32) / 255; pm = z["papyrus"] > 0; valid = ndi.binary_erosion(pm, iterations=3)
    m, _ = layout.binarize(ink, valid)
    lay = layout.detect(m, valid, um=UM, spacing_um=(2500, 15000), colgap_um=3000); lay = layout.measure(lay, m, UM)
    return lay, m, valid
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inkdir"); ap.add_argument("--overlay", type=int, default=0); A = ap.parse_args()
    idx = [json.loads(l) for l in open(A.inkdir + "/index.jsonl")]; out = open(A.inkdir + "/layout.jsonl", "w"); nov = 0; nt = 0
    for r in idx:
        if r.get("skip"): continue
        f = f"{A.inkdir}/{r['pn']}_{r['k']}.npz"; lay, m, valid = run(np.load(f))
        cols = []
        for c in lay["columns"]:
            edge = (~valid[:, max(0, c["x0"] - 5):c["x0"] + 1]).all() == False and (~valid[:, c["x0"] - 5:c["x0"]]).any() if c["x0"] >= 5 else True
            cols.append({k: c.get(k) for k in ("x0", "x1", "n_lines", "spacing_um", "spacing_cv", "height_um", "stroke_um", "slope_sd_deg", "straight_um", "line_contrast", "text")}
                        | {"width_mm": (c["x1"] - c["x0"]) * UM / 1000})
        nt += any(c["text"] for c in cols)
        out.write(json.dumps({"pn": r["pn"], "k": r["k"], "date1": r["date1"], "date2": r["date2"], "genre": r["genre"], "columns": cols}) + "\n")
        if nov < A.overlay and any(c["text"] for c in cols):
            layout.overlay(m.astype(np.float32), lay, f"{A.inkdir}/layout_{r['pn']}_{r['k']}.png"); nov += 1
    print(len(idx), "photos;", nt, "with a text column")
if __name__ == "__main__": main()
