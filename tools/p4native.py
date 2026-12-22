"""p4native.py OUT [--boxes B0,B1,...] [--guard G (512)]: mega2 ft2's native 2.4 um Paris 4 items2 rows from the labelled train boxes
($MEGA_DATA/p4train/boxes.txt: scan 20260411134726 level-0 voxels, 1280^3; bN/target.zarr their 9.362 um irt labels, 328^3).
Per box: the CT fetched from the open-data bucket (level 0, raw chunks) -> OUT/bN/ct.zarr, the labels upsampled (nearest, 2.403 / 9.362)
-> OUT/bN/target.zarr (both zarr v2, chunks 128, blosc zstd); then OUT/items2-p4n.tsv (name ct coarse tg cf src w enc box).
Never the eval regions: the p4h ink-eval box (z 64512-65024, y 15360-15872, x 15872-16384) and the Paris 4 harness band
(sslsources zex, z 50000-55000), each grown by the guard; a box within them is skipped. Every box goes through build/reserved -r first.
Run on the desk under nice 19 from the mega checkout."""
import os, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr4pairs import fetch_box, reserved_ok

URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0"
EVAL = [((64512, 15360, 15872), (65024, 15872, 16384)), ((50000, 0, 0), (55000, 1 << 30, 1 << 30))]
R = 2.403 / 9.362

def near(lo, hi, g):
    if os.environ.get("MEGA_P4HOLD", "0") != "1": return False   # (user 12-18: only the reserved third is held out; MEGA_P4HOLD=1 the old rule)
    return any(all(lo[a] < e1[a] + g and hi[a] > e0[a] - g for a in range(3)) for e0, e1 in EVAL)

def zwrite(path, a):
    import zarr
    from numcodecs import Blosc
    z = zarr.open_array(path, mode="w", shape=a.shape, chunks=(128, 128, 128), dtype="u1", zarr_format=2,
                        compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE), fill_value=0)
    z[:] = a

def main():
    out = sys.argv[1]
    want, g = None, 512
    for i, a in enumerate(sys.argv):
        if a == "--boxes": want = set(sys.argv[i + 1].split(","))
        if a == "--guard": g = int(sys.argv[i + 1])
    os.makedirs(out, exist_ok=True)
    rows = []
    for k, ln in enumerate(open(MEGA_DATA + "/p4train/boxes.txt")):
        f = ln.split()
        if len(f) < 8: continue
        name, lo, hi = f"b{k}", tuple(map(int, f[2:5])), tuple(map(int, f[5:8]))
        if want and name not in want: continue
        if near(lo, hi, g): print(f"{name}: within {g} of an eval region, skipped", flush=True); continue
        if not reserved_ok([f"{f[0]} {f[1]} " + " ".join(map(str, lo + hi))], os.path.join(out, "boxes.log")):
            print(f"{name}: reserved, skipped", flush=True); continue
        d = os.path.join(out, name)
        n = tuple(hi[a] - lo[a] for a in range(3))
        if not os.path.exists(os.path.join(d, "done")):
            os.makedirs(d, exist_ok=True)
            ct = fetch_box(URL, lo[0], lo[1], lo[2], n)
            zwrite(os.path.join(d, "ct.zarr"), ct)
            import zarr
            t9 = zarr.open_array(f"{MEGA_DATA}/p4train/{name}/target.zarr", mode="r")[:]
            ix = [np.minimum((np.arange(n[a]) * R).astype(np.int64), t9.shape[a] - 1) for a in range(3)]
            tg = t9[ix[0]][:, ix[1]][:, :, ix[2]]
            zwrite(os.path.join(d, "target.zarr"), tg)
            open(os.path.join(d, "done"), "w").write(f"{lo} {hi} fg {float((ct > 0).mean()):.3f} labelled {float((tg > 0).mean()):.3f}\n")
        print(f"{name}: {open(os.path.join(d, 'done')).read().strip()}", flush=True)
        rows.append(f"p4n-{name}\t{d}/ct.zarr\t-\t{d}/target.zarr\t-\tscroll:PHercParis4,labels:vc-ink-human,2.4um-native\t4\tirt\t-")
    with open(os.path.join(out, "items2-p4n.tsv"), "w") as fo:
        fo.write("name\tct\tcoarse\ttg\tcf\tsrc\tw\tenc\tbox\n" + "\n".join(rows) + "\n")
    print(f"{len(rows)} rows -> {out}/items2-p4n.tsv", flush=True)

if __name__ == "__main__":
    main()
