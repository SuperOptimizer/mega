"""bankstat.py OUT.tsv TSV... | --item ZARR... [--um U (37.45)] [--planes N (4)]: whole-scan normalisation statistics per SOURCE SCAN of the distill
banks (user 12-19: the next S1 phase, S2 and mega2 inference use whole-scan statistics; computed once, on the CPU, from each scan's
coarse level, the reserved region excluded; stored with the bank indexes; the same mapping at inference).

TSV...: bank plans / indexes ("k NAME ..."; NAME = sslsources.tsv's first column, SCROLL-SCAN). For each distinct NAME:
  level L: the pyramid level whose voxel (um x 2^L) is nearest U (37.45 um = 4 x 9.362: a 2.4 um scan's level 4, a 9.362 um scan's
           level 2), so 2.4 um training scans and 9 um inference scans are measured at the same physical resolution (the coarse
           level averages away the voxel noise, which differs between them).
  chunks:  every chunk of level L; its level-0 box goes through build/reserved -r (data/reserved.tsv) and a reserved chunk is never
           read; Paris 4's p4h box and harness band (z 50000-55000) are skipped (the ink eval region).
  sample:  N mid-planes per chunk (z at (i + 0.5) / N of the chunk), one HTTP range each (raw chunks, compressor null).
  stats:   as src/scanstat.c: Otsu t over the voxels > 0; papyrus = voxels > t: mu, sd; voxels > 0: mu0, sd0. mu_d, sd_d: the same
           histogram through M1's intensity curve (data/degmodel-v1.json; zeros stay 0), Otsu again: the stats of the scan as distill's
           view b / c (degraded to 9.362 um) sees it.
The MAPPING (mega2's input, train and inference alike): x = (u8 - mu) / sd with the stats of the scan the voxels come from; at inference
the u8 is sr4's output for a 9 um scan (sr4 keeps its input's intensity scale), with the 9 um scan's own stats from this tool.
Cached per scan in $MEGA_DATA/scanstat/NAME-coarse.json. OUT.tsv: name level um chunks used reserved t mu sd mu0 sd0 npapyrus mu_d sd_d.
--item ZARR...: each item's sidecar ZARR.wscan.txt ("wscan 1 MU SD NAME MODE", src/scanstat.c wscan_get: ft2 MEGA_WSCAN=1 and infer2 for a
m2.meta.norm 1 checkpoint) from its source scan's row: native / real items mu sd, items degraded from a 2.4 um scan mu_d sd_d.
Run from a mega checkout on the desk (build/reserved), niced."""
import json, math, os, subprocess, sys, urllib.request
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanstat import otsu, moments, P4, P4H, P4BAND

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = MEGA_DATA + "/scanstat"

def sources():
    S = {}
    for ln in open(os.path.join(ROOT, "data/sslsources.tsv")):
        if ln.startswith("#") or not ln.strip(): continue
        f = ln.rstrip("\n").split("\t")
        S[f[0]] = dict(scroll=f[1], scan=f[2], um=float(f[3]), base=f[6].rstrip("/"))
    return S

def jget(url):
    for t in range(5):
        try: return json.loads(urllib.request.urlopen(url, timeout=60).read())
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
    raise RuntimeError(f"bankstat: {url}: unreachable")

def reserved(lines, log):
    """per line True when RESERVED (build/reserved -r prints one verdict a box, in order)"""
    r = subprocess.run([os.path.join(ROOT, "build/reserved"), "-r", "-t", os.path.join(ROOT, "data/reserved.tsv"), "-l", log, "-"],
                       input="\n".join(lines) + "\n", text=True, capture_output=True)
    if r.returncode == 2: raise RuntimeError("reserved: " + r.stderr.strip())
    out = [ln for ln in r.stdout.split("\n") if ln.strip()]
    if len(out) != len(lines): raise RuntimeError(f"reserved: {len(out)} verdicts for {len(lines)} boxes")
    return ["RESERVED" in ln for ln in out]

def scan_stats(name, src, U, NP):
    os.makedirs(CACHE, exist_ok=True); cp = os.path.join(CACHE, f"{name}-coarse.json")
    if os.path.exists(cp):
        R = json.load(open(cp))
        if R.get("target_um") == U and R.get("planes") == NP: return R
    sh0 = jget(src["base"] + "/0/.zarray")["shape"]
    L = min(range(8), key=lambda l: abs(math.log(src["um"] * 2 ** l / U)))
    while (za := jget(f"{src['base']}/{L}/.zarray")) is None: L -= 1
    if za.get("compressor") is not None or za["dtype"] not in ("|u1", "<u1", "u1"): raise RuntimeError(f"{name} level {L}: not raw u8")
    S, cs, sep = za["shape"], za["chunks"], za.get("dimension_separator", ".")
    f = [sh0[a] / S[a] for a in range(3)]
    nc = [(S[a] + cs[a] - 1) // cs[a] for a in range(3)]
    keys = [(z, y, x) for z in range(nc[0]) for y in range(nc[1]) for x in range(nc[2])]
    box = lambda k: [int(k[a] * cs[a] * f[a]) for a in range(3)] + [int(min((k[a] + 1) * cs[a], S[a]) * f[a] + 0.999) for a in range(3)]
    lines, keep = [], []
    for k in keys:
        b = box(k); lines.append(f"{src['scroll']} {src['scan']} {b[0]} {b[1]} {b[2]} {min(b[3], sh0[0])} {min(b[4], sh0[1])} {min(b[5], sh0[2])}")
    res = reserved(lines, os.path.join(CACHE, "boxes.log"))
    nres = nev = 0
    for k, r in zip(keys, res):
        if r: nres += 1; continue
        b = box(k)
        if (src["scroll"], src["scan"]) == P4 and (b[0] < P4BAND[1] and b[3] > P4BAND[0] or all(b[a] < P4H[a][1] and b[3 + a] > P4H[a][0] for a in range(3))):
            nev += 1; continue
        keep.append(k)
    def planes(k):
        cz, cy, cx = k; nz = min(cs[0], S[0] - cz * cs[0]); ny = min(cs[1], S[1] - cy * cs[1]); nx = min(cs[2], S[2] - cx * cs[2])
        h = np.zeros(256, np.int64); ok = 0
        for i in range(NP):
            m = int((i + 0.5) * nz / NP); pb = cs[1] * cs[2]
            req = urllib.request.Request(f"{src['base']}/{L}/{cz}{sep}{cy}{sep}{cx}", headers={"Range": f"bytes={m * pb}-{(m + 1) * pb - 1}"})
            for t in range(4):
                try: b = urllib.request.urlopen(req, timeout=60).read(); break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404): return h, -1   # (an absent chunk: all zero)
                    b = None
                except Exception: b = None
            if b is None or len(b) != pb: continue
            a = np.frombuffer(b, np.uint8).reshape(cs[1], cs[2])[:ny, :nx]
            h += np.bincount(a.ravel(), minlength=256); ok += 1
        return h, ok
    h = np.zeros(256, np.int64); used = 0
    with ThreadPoolExecutor(16) as ex:
        for hh, ok in ex.map(planes, keep):
            h += hh; used += ok > 0
    t = otsu(h); mu0, sd0 = moments(h, 1); mu, sd = moments(h, t + 1)
    R = dict(name=name, level=L, um=src["um"] * 2 ** L, target_um=U, planes=NP, chunks=len(keys), used=used, reserved=nres, evalskip=nev,
             t=int(t), mu=mu, sd=sd, mu0=mu0, sd0=sd0, npap=int(h[t + 1:].sum()), h=h.tolist())
    json.dump(R, open(cp + ".part", "w")); os.replace(cp + ".part", cp)
    return R

def item(zp, S, degstats, U, NP):
    """--item ZARR: the sidecar ZARR.wscan.txt for a crop item (ft2 rows, infer2 harness arrays) from its source scan (scanstat.py's
    item_source: prep.json / boxes.txt): native 2.4 um and real 9 um items the scan's own mu sd, items degraded from a 2.4 um scan its
    mu_d sd_d (they are what M1 makes of it, as distill's view c)"""
    from scanstat import item_source
    s = item_source(zp)
    if s is None: sys.exit(f"bankstat: {zp}: no source scan known (prep.json / boxes.txt)")
    scroll, scan, mode = s[0], s[1], s[2]; n = f"{scroll}-{scan}"
    if n not in S: sys.exit(f"bankstat: {zp}: {n} not in data/sslsources.tsv")
    R = scan_stats(n, S[n], U, NP)
    mu, sd = degstats(R["h"]) if mode == "deg" else (R["mu"], R["sd"])
    p = zp.rstrip("/") + ".wscan.txt"
    with open(p + ".part", "w") as f: f.write(f"wscan 1 {mu:.9g} {sd:.9g} {n} {mode}\n")
    os.replace(p + ".part", p)
    print(f"bankstat: {zp}: {n} {mode}: mu {mu:.2f} sd {sd:.2f} -> {p}", flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]; U, NP = 37.45, 4
    for o, v in (("--um", "U"), ("--planes", "NP")):
        if o in a: i = a.index(o); globals()[v] = type(globals()[v])(a[i + 1]); del a[i:i + 2]
    if len(a) < 2: sys.exit(__doc__)
    S = sources(); names = []
    M = json.load(open(os.path.join(ROOT, "data/degmodel-v1.json")))
    def degstats(h):
        v = np.rint(np.interp(np.arange(256.0), M["curve_src"], M["curve_dst"])).clip(0, 255).astype(int); v[0] = 0
        hd = np.zeros(256, np.int64); np.add.at(hd, v, np.array(h, np.int64)); td = otsu(hd)
        return moments(hd, td + 1)
    if a[0] == "--item":
        for zp in a[1:]: item(zp, S, degstats, U, NP)
        sys.exit(0)
    for p in a[1:]:
        for ln in open(p):
            f = ln.split()
            if len(f) > 1 and not ln.startswith("#") and f[1] not in names: names.append(f[1])
    rows = []
    for n in names:
        if n not in S: sys.exit(f"bankstat: {n}: not in data/sslsources.tsv")
        R = scan_stats(n, S[n], U, NP)
        print(f"bankstat: {n}: level {R['level']} ({R['um']:.1f} um), {R['used']}/{R['chunks']} chunks ({R['reserved']} reserved, {R['evalskip']} eval "
              f"region): papyrus > {R['t']} mu {R['mu']:.2f} sd {R['sd']:.2f}; > 0 {R['mu0']:.2f}/{R['sd0']:.2f} ({R['npap']} voxels)", flush=True)
        if R["npap"] < 100000: sys.exit(f"bankstat: {n}: too few papyrus voxels")
        R["mu_d"], R["sd_d"] = degstats(R["h"])
        print(f"bankstat: {n}: degraded (M1 curve): papyrus mu {R['mu_d']:.2f} sd {R['sd_d']:.2f}", flush=True)
        rows.append(R)
    with open(a[0] + ".part", "w") as f:
        f.write("#name\tlevel\tum\tchunks\tused\treserved\tt\tmu\tsd\tmu0\tsd0\tnpapyrus\tmu_d\tsd_d\n")
        for R in rows:
            f.write(f"{R['name']}\t{R['level']}\t{R['um']:.4g}\t{R['chunks']}\t{R['used']}\t{R['reserved']}\t{R['t']}\t{R['mu']:.6g}\t{R['sd']:.6g}"
                    f"\t{R['mu0']:.6g}\t{R['sd0']:.6g}\t{R['npap']}\t{R['mu_d']:.6g}\t{R['sd_d']:.6g}\n")
    os.replace(a[0] + ".part", a[0])
    print(f"bankstat: {len(rows)} scans -> {a[0]}")
