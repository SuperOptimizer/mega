"""lettermasks.py OUT.npz [SCROLL ...]: single traced letters from the open-data letter-shaped ink labels of scrolls other
than PHerc.Paris.4 (its letters are an eval set: kept out of anything painted). Components are found on level 2 (4x) and cut
from level 0 (nominal 2.4 um) with a margin; merged letters (too wide) and specks are dropped.
OUT.npz: masks (object array of u8 0/255 level-0 crops), scroll, seg, bbox (level-0 y0 x0 y1 x1), h_um, w_um."""
import sys, os, glob, numpy as np, zarr
from scipy import ndimage as ndi
L = os.environ["PAPYRUS_LABELS_ROOT"]              # the ink-segments directory holding one folder per scroll
DEFAULT = ["PHerc0009B", "PHerc0139", "PHerc0500P2", "PHerc0814", "PHerc0841", "PHerc1667"]
def main():
    out = sys.argv[1]; scrolls = sys.argv[2:] or DEFAULT; R = {k: [] for k in ("masks", "scroll", "seg", "bbox", "h_um", "w_um")}
    assert "PHercParis4" not in scrolls
    for sc in scrolls:
        for g in sorted(glob.glob(f"{L}/{sc}/*")):
            ds = glob.glob(g + "/ink-labels/*/*/")
            if not ds: continue
            d = ds[0]; um = float(d.split("/")[-3].split("um")[0]); z0 = zarr.open(d + "inklabels.zarr", mode="r")["0"]
            i2 = np.asarray(zarr.open(d + "inklabels.zarr", mode="r")["2"]) > 127
            lab, n = ndi.label(i2, np.ones((3, 3))); sl = ndi.find_objects(lab)
            h = np.array([s[0].stop - s[0].start for s in sl]); w = np.array([s[1].stop - s[1].start for s in sl]); a = ndi.sum(i2, lab, range(1, n + 1))
            big = a > np.percentile(a, 20) if n else a
            if not big.any(): continue
            hm = np.median(h[big]); kept = 0
            for k, s in enumerate(sl):
                if not big[k] or not (0.45 * hm <= h[k] <= 1.7 * hm) or w[k] > 1.5 * hm: continue
                y0, x0, y1, x1 = (s[0].start - 2) * 4, (s[1].start - 2) * 4, (s[0].stop + 2) * 4, (s[1].stop + 2) * 4
                y0, x0 = max(y0, 0), max(x0, 0); m = np.asarray(z0[y0:y1, x0:x1]) > 127
                ml, mn = ndi.label(m, np.ones((3, 3)))
                if mn > 1:                                               # keep the component this letter is (largest), drop neighbours' bits
                    sz = ndi.sum(m, ml, range(1, mn + 1)); m = ml == (1 + int(np.argmax(sz)))
                R["masks"].append((m * 255).astype(np.uint8)); R["scroll"].append(sc); R["seg"].append(os.path.basename(g))
                R["bbox"].append((y0, x0, y1, x1)); R["h_um"].append(h[k] * 4 * um); R["w_um"].append(w[k] * 4 * um); kept += 1
            print(sc, os.path.basename(g)[:40], um, "um:", n, "components,", kept, "letters", flush=True)
    M = np.empty(len(R["masks"]), object); M[:] = R["masks"]
    np.savez_compressed(out, masks=M, **{k: np.array(v) for k, v in R.items() if k != "masks"}); print(len(M), "letters")
if __name__ == "__main__": main()
