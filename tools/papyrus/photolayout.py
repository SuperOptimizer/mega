"""photolayout.py INKDIR [--overlay N]: layout.py on every photo ink map of photoink.py (100 um/px): per text column the
line spacing, letter height, stroke width, slope spread, line straightness and column width, with the catalogue date and
genre -> INKDIR/layout.jsonl. Columns touching the papyrus edge are marked truncated (width is a lower bound). Layout only."""
import sys, os, json, argparse, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import layout
UM = 100.0
def run(z, turn=0):
    ink = np.rot90(z["ink"], turn).astype(np.float32) / 255; pm = np.rot90(z["papyrus"], turn) > 0; valid = ndi.binary_erosion(pm, iterations=3)
    m, _ = layout.binarize(ink, valid)
    lay = layout.detect(m, valid, um=UM, spacing_um=(2500, 15000), colgap_um=3000); lay = layout.measure(lay, m, UM)
    return lay, m, valid
def best_run(z, rot):
    """photoink turned the photo by rot quarter turns to put its chart at the bottom; APIS photos are mostly shot with the
    papyrus upright in the original frame, so try the original orientation (turn = -rot) and a quarter turn from it, keep the
    one with the stronger text columns (sum of line contrast). The quarter-turned case is upside-down-ambiguous (flagged)."""
    best = None
    for turn in ((-rot) % 4, (1 - rot) % 4):
        lay, m, valid = run(z, turn); sc = sum(c["line_contrast"] for c in lay["columns"] if c.get("text"))
        if best is None or sc > best[0]: best = (sc, turn, lay, m, valid)
    return best[1:]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inkdir"); ap.add_argument("--overlay", type=int, default=0); A = ap.parse_args()
    idx = [json.loads(l) for l in open(A.inkdir + "/index.jsonl")]; out = open(A.inkdir + "/layout.jsonl", "w"); nov = 0; nt = 0
    for r in idx:
        if r.get("skip"): continue
        f = f"{A.inkdir}/{r['pn']}_{r['k']}.npz"; turn, lay, m, valid = best_run(np.load(f), r.get("rot90", 0))
        cols = []
        for c in lay["columns"]:
            edge = (~valid[:, max(0, c["x0"] - 5):c["x0"] + 1]).all() == False and (~valid[:, c["x0"] - 5:c["x0"]]).any() if c["x0"] >= 5 else True
            cols.append({k: c.get(k) for k in ("x0", "x1", "n_lines", "spacing_px", "spacing_um", "spacing_cv", "height_um", "stroke_um", "slope_sd_deg", "straight_um", "line_contrast", "text")}
                        | {"width_mm": (c["x1"] - c["x0"]) * UM / 1000, "lines": [{"pts": L["pts"], "slope_deg": L.get("slope_deg")} for L in c["lines"]]})
        nt += any(c["text"] for c in cols)
        out.write(json.dumps({"pn": r["pn"], "k": r["k"], "side": r.get("side"), "turn": turn, "orient_ambiguous": (turn + r.get("rot90", 0)) % 4 != 0, "date1": r["date1"], "date2": r["date2"], "genre": r["genre"], "columns": cols}) + "\n")
        if nov < A.overlay and any(c["text"] for c in cols):
            layout.overlay(m.astype(np.float32), lay, f"{A.inkdir}/layout_{r['pn']}_{r['k']}.png"); nov += 1
    print(len(idx), "photos;", nt, "with a text column")
if __name__ == "__main__": main()
