"""judge2.py: mega as a second judge of a90f's inkpaint repaints (2026-12-17). A judge2-NNN dir holds manifest.tsv (name, kind,
variant, paint, corner_z/y/x, shell, ink_mask, noink_mask): 128^3 u8 zstd raw z-y-x repaints of the Paris 4 ESRF 2.4 um scan
20260411134726 at level-0 corner (z, y, x), and 128^3 masks (1 = in).
  judge2.py prep DIR OUT [J]: per name the 1024^3 2.4 um region centred on its 128^3 (S3 chunks into OUT/src, shared), M1-degraded
    (tools/degrade.py, data/degmodel-v1.json, one seed a name) to 9.362 um: OUT/NAME/orig/vol9.zarr, and per repaint the same with
    the 128^3 pasted in: OUT/NAME-VARIANT/paint/vol9.zarr; the masks resampled as M1 resamples (plain box + trilinear) and kept
    where >= 0.5: OUT/NAME-VARIANT/masks9.npz (ink, noink, ring = 2 voxels around ink, outside it). J processes (default 4).
  judge2.py score DIR OUT PRED: mean p (ink.u8/255 of OUT/.../{orig,paint}/pred-PRED) on ink / noink / ring and the AUC ink vs noink,
    orig -> paint, a line a repaint, then the means by kind and variant."""
import json, os, subprocess, sys, zlib
from multiprocessing import Pool
import numpy as np, zarr
from scipy.ndimage import binary_dilation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0"
E, H = 1024, 512
MODEL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "degmodel-v1.json")))

def fetch_box(url, d, o, e, c=128):   # (tools/p4prep.py's)
    import urllib.request
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(d + "/.zarray") or os.path.getsize(d + "/.zarray") < 2:   # (an empty .zarray once: retried)
        for t in range(5):
            b = urllib.request.urlopen(url + "/.zarray").read()
            if len(b) > 2: open(d + "/.zarray", "wb").write(b); break
            import time; time.sleep(10)
        else: raise RuntimeError(f"{url}/.zarray came back empty")
    ks = [f"{a}/{b}/{c_}" for a in range(o[0] // c, (o[0] + e - 1) // c + 1) for b in range(o[1] // c, (o[1] + e - 1) // c + 1)
          for c_ in range(o[2] // c, (o[2] + e - 1) // c + 1)]
    todo = [k for k in ks if not os.path.exists(f"{d}/{k}")]
    for k in todo: os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf -o "{d}/{{}}" "{url}/{{}}" || rm -f "{d}/{{}}"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))

def rd(p):   # (a 68-slice read once, judge2-777, the file whole afterwards: retried)
    for t in range(3):
        b = subprocess.run(["zstd", "-dqc", p], capture_output=True).stdout
        if len(b) == 128 ** 3: return np.frombuffer(b, np.uint8).reshape(128, 128, 128)
        import time; time.sleep(5)
    raise RuntimeError(f"{p}: {len(b)} bytes, not 128^3")

def wz(p, v):
    from numcodecs import Blosc
    z = zarr.open(p, mode="w", shape=v.shape, chunks=(128, 128, 128), dtype="u1", compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
    z[:] = v

def rows(d): 
    L = [l.rstrip("\n").split("\t") for l in open(d + "/manifest.tsv")]
    return [dict(zip(L[0], r)) for r in L[1:] if r and r[0]]

def mask9(m):   # a 128^3 mask at the region's centre -> the 9.362 um grid, M1's plain resample, >= 0.5
    full = np.zeros((E, E, E), np.float32); full[H - 64:H + 64, H - 64:H + 64, H - 64:H + 64] = m
    return degrade.plain(full, 2.4) >= 0.5

def prep_name(a):
    d, out, name, rs = a
    r0 = rs[0]; o = [int(r0["corner_" + k]) + 64 - H for k in "zyx"]
    src = f"{out}/src/{name}"; fetch_box(URL, src, o, E)
    v = zarr.open(src, mode="r")[o[0]:o[0] + E, o[1]:o[1] + E, o[2]:o[2] + E]
    seed = zlib.crc32(name.encode())
    if not os.path.exists(f"{out}/{name}/orig/vol9.zarr/.zarray"):
        wz(f"{out}/{name}/orig/vol9.zarr", degrade.downscale(v, 2.4, MODEL, np.random.default_rng(seed)))
    for r in rs:
        k = f"{out}/{name}-{r['variant']}"
        if not os.path.exists(k + "/paint/vol9.zarr/.zarray"):
            w = v.copy(); w[H - 64:H + 64, H - 64:H + 64, H - 64:H + 64] = rd(f"{d}/{r['paint']}")
            wz(k + "/paint/vol9.zarr", degrade.downscale(w, 2.4, MODEL, np.random.default_rng(seed)))
        if not os.path.exists(k + "/masks9.npz"):
            ink, no = mask9(rd(f"{d}/{r['ink_mask']}")), mask9(rd(f"{d}/{r['noink_mask']}"))
            np.savez_compressed(k + "/masks9.npz", ink=ink, noink=no & ~ink, ring=binary_dilation(ink, iterations=2) & ~ink)
    return f"{name}: {len(rs)} repaint(s)"

def auc(s, y):
    if y.all() or not y.any(): return float("nan")
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); cs = np.cumsum(cnt); r = (cs - (cnt - 1) / 2.0)[inv]
    n1 = y.sum(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))

if __name__ == "__main__":
    mode, d, out = sys.argv[1], sys.argv[2], sys.argv[3]; R = rows(d)
    if mode == "prep":
        by = {}
        for r in R: by.setdefault(r["name"], []).append(r)
        with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as p:
            for s in p.imap_unordered(prep_name, [(d, out, n, rs) for n, rs in by.items()]): print(s, flush=True)
    else:
        pn = sys.argv[4]; acc = {}
        for r in R:
            k = f"{out}/{r['name']}-{r['variant']}"; M = np.load(k + "/masks9.npz"); res = []
            for side in (f"{out}/{r['name']}/orig", k + "/paint"):
                j = json.load(open(f"{side}/pred-{pn}/infer.json"))
                p = np.frombuffer(subprocess.run(["zstd", "-dqc", f"{side}/pred-{pn}/ink.u8.zst"], capture_output=True, check=True).stdout,
                                  np.uint8).reshape(j["shape"]).astype(np.float32) / 255
                sl = tuple(slice(int(o_), int(o_) + n_) for o_, n_ in zip(j["origin"], j["shape"]))
                P = np.zeros(M["ink"].shape, np.float32); P[sl] = p[tuple(slice(0, s_.stop - s_.start) for s_ in sl)]
                m = M["ink"] | M["noink"]
                res.append((P[M["ink"]].mean(), P[M["noink"]].mean(), P[M["ring"]].mean(), auc(P[m], M["ink"][m])))
            (a, b) = res
            print(f"{r['name']} {r['kind']} {r['variant']}: ink p {a[0]:.3f} -> {b[0]:.3f}  noink {a[1]:.3f} -> {b[1]:.3f}  ring {a[2]:.3f} -> "
                  f"{b[2]:.3f}  AUC {a[3]:.3f} -> {b[3]:.3f}  (ink {int(M['ink'].sum())} vox, noink {int(M['noink'].sum())})")
            acc.setdefault((r["kind"], r["variant"]), []).append(a + b)
        for (kd, vr), L in sorted(acc.items()):
            m = np.nanmean(np.array(L), 0)
            print(f"MEAN {kd} {vr} ({len(L)}): ink p {m[0]:.3f} -> {m[4]:.3f}  noink {m[1]:.3f} -> {m[5]:.3f}  ring {m[2]:.3f} -> {m[6]:.3f}  "
                  f"AUC {m[3]:.3f} -> {m[7]:.3f}")
