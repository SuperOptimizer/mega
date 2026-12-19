"""m5regions.py OUT [N R SEED]: M5's self-training regions. From data/sslsources.tsv's real 7.5-9.5 um scans (level 0), N regions
(default 4) of R^3 (default 384) at 9.362 um per scan, on papyrus.
Never read:
  - the ink9 harness scrolls (PHerc0139, PHerc0814, PHerc1667); fragments 5 and 6 and the Paris 4 band (sslsources leaves them out);
  - any z at or above the source's zmax (the Grand Prize volumes' reserved top third).
Every level-0 box is checked by `build/reserved` (OUT/boxes.log) before its chunks are fetched; a refused box is skipped.
Picking: the scan's level 5 (1/32) is read (all of it below zmax); candidates are scored by their papyrus fraction (voxels above the
scan's Otsu level among the nonzero ones), with at most 10% zeros (outside the mask); the best N in [0.2, 0.65] papyrus, at least
2 R apart. Each region's level-0 chunks (R * 9.362 / um voxels a side) are fetched to OUT/NAME/src, resampled to R^3 (linear),
written to OUT/NAME/vol9.zarr (u8, chunks 128, blosc zstd) with OUT/NAME/boxes.txt, and src is deleted. Rerunning skips built ones.
Writes OUT/regions.tsv (name scroll scan um cz cy cx side0 papyrus)."""
import json, os, shutil, subprocess, sys
import numpy as np
import zarr
from numcodecs import Blosc
from scipy.ndimage import zoom

OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4; R = int(sys.argv[3]) if len(sys.argv) > 3 else 384
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCL = {"PHerc0139", "PHerc0814", "PHerc1667"}
os.makedirs(OUT, exist_ok=True)

def fetch(url, d, zyx0, zyx1, c):
    os.makedirs(d, exist_ok=True)
    subprocess.run(["curl", "-sf", "-o", d + "/.zarray", url + "/.zarray"], check=True)
    keys = [f"{z}/{y}/{x}" for z in range(max(zyx0[0], 0) // c[0], (zyx1[0] - 1) // c[0] + 1) for y in range(max(zyx0[1], 0) // c[1], (zyx1[1] - 1) // c[1] + 1)
            for x in range(max(zyx0[2], 0) // c[2], (zyx1[2] - 1) // c[2] + 1)]
    todo = [k for k in keys if not os.path.exists(d + "/" + k)]
    for k in todo: os.makedirs(os.path.dirname(d + "/" + k), exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{url}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))

def zarray(url):
    r = subprocess.run(["curl", "-sf", url + "/.zarray"], capture_output=True)
    return json.loads(r.stdout) if r.returncode == 0 else None

def otsu(v):
    h, e = np.histogram(v, 256, (0, 256)); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; m0 = np.cumsum(h * c); mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"): s = (mt * w0 / w0[-1] - m0) ** 2 / (w0 * w1)
    return c[int(np.nanargmax(s))]

# MEGA_P4HOLD=1: the old Paris 4 hold-outs (its other scans, the harness band = sslsources zex, p4h's z +-512). Default off: user
# 12-18, "lets only hold out the 1/3 of the ink prize scrolls. literally everything else is fair game" - the reserved third
# (build/reserved -r, zmax) is the only exclusion; Paris 4 scores are optimistic.
P4HOLD = os.environ.get("MEGA_P4HOLD", "0") == "1"

rows, seen = [], set()
for ln in open(ROOT + "/data/sslsources.tsv"):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.rstrip("\n").split("\t")
    name, scroll, scan, um, level, url = f[0], f[1], f[2], float(f[3]), int(f[4]), f[6]
    zmax, zex0, zex1 = int(f[9]), int(f[10]), int(f[11])
    if level != 0 or not 7.5 <= um <= 9.5 or scroll in EXCL or scan in seen: continue
    # (Paris 4: only 20260411134726, never p4h's z +-512 - as distill / sr4pairs / feed; none is 7.5-9.5 um today, 12-18)
    if P4HOLD and scroll == "PHercParis4" and scan != "20260411134726": continue
    if not P4HOLD: zex0 = zex1 = 0
    elif scroll == "PHercParis4": zex0, zex1 = 50000, 65024 + 512   # (one range over the band and p4h: drops z 55000-64000 too)
    seen.add(scan); rows.append((scroll, scan, um, url, zmax, zex0, zex1))
print(f"{len(rows)} scans", flush=True)
tsv = open(OUT + "/regions.tsv", "a")
rng = np.random.default_rng(SEED)
for scroll, scan, um, url, zmax, zex0, zex1 in rows:
    a0 = zarray(url + "/0")
    if a0 is None: print(f"{scan}: no level 0"); continue
    sh0 = a0["shape"]; S0 = int(np.ceil(R * 9.362 / um))
    L = next((l for l in (5, 4) if zarray(f"{url}/{l}")), None)
    if L is None: print(f"{scan}: no level 4/5"); continue
    aL = zarray(f"{url}/{L}"); f_ = 2 ** L; zlim = min(zmax, sh0[0])
    pv = f"{OUT}/_preview/{scan}-L{L}"
    fetch(f"{url}/{L}", pv, [0, 0, 0], [min(aL["shape"][0], zlim // f_), aL["shape"][1], aL["shape"][2]], aL["chunks"])
    P = np.asarray(zarr.open(pv, mode="r")[: zlim // f_])
    nz = P[P > 0]
    if nz.size < 1000: print(f"{scan}: empty preview"); continue
    th = otsu(nz); s = max(S0 // f_, 2)
    cand = []
    for _ in range(4000):
        c = rng.integers([s // 2 + 1] * 3, np.array(P.shape) - s // 2 - 1)
        if (c[0] + s // 2) * f_ >= zlim or (zex1 > zex0 and not ((c[0] + s // 2) * f_ < zex0 or (c[0] - s // 2) * f_ >= zex1)): continue
        b = P[c[0] - s // 2:c[0] + s // 2, c[1] - s // 2:c[1] + s // 2, c[2] - s // 2:c[2] + s // 2]
        z0 = (b == 0).mean()
        if z0 > 0.1: continue
        pf = (b > th).mean()
        if 0.2 <= pf <= 0.65: cand.append((pf, tuple(c)))
    cand.sort(reverse=True); pick = []
    for pf, c in cand:
        if all(max(abs(np.array(c) - np.array(q))) * f_ >= 2 * S0 for _, q in pick): pick.append((pf, c))
        if len(pick) == N: break
    print(f"{scan} ({scroll}, {um} um, level {L} preview {P.shape}, Otsu {th:.0f}): {len(cand)} candidates, {len(pick)} picked", flush=True)
    for i, (pf, c) in enumerate(pick):
        nm = f"{scroll}-{scan}-m{i}"; od = f"{OUT}/{nm}"
        if os.path.exists(od + "/vol9.zarr/.zarray"): continue
        lo = [int(v) * f_ - S0 // 2 for v in c]; hi = [v + S0 for v in lo]
        if hi[0] > zlim or min(lo) < 0 or any(h > m for h, m in zip(hi, sh0)): print(f"{nm}: outside the readable volume, skipped"); continue
        box = f"{scroll} {scan} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}"
        r = subprocess.run([ROOT + "/build/reserved", "-l", OUT + "/boxes.log", "-"], input=box + "\n", capture_output=True, text=True)
        if r.returncode != 0: print(f"{nm}: RESERVED, skipped ({r.stdout.strip()[:120]})"); continue
        fetch(url + "/0", od + "/src", lo, hi, a0["chunks"])
        v = np.asarray(zarr.open(od + "/src", mode="r")[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        v = zoom(v, R / S0, order=1)[:R, :R, :R]
        zo = zarr.open(od + "/vol9.zarr", mode="w", shape=(R, R, R), chunks=(128, 128, 128), dtype="u1",
                       compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
        zo[:] = v
        open(od + "/boxes.txt", "w").write(box + "\n")
        shutil.rmtree(od + "/src")
        print(f"{nm}\t{scroll}\t{scan}\t{um}\t{lo[0] + S0 // 2}\t{lo[1] + S0 // 2}\t{lo[2] + S0 // 2}\t{S0}\t{pf:.3f}", file=tsv, flush=True)
        print(f"{nm}: built, papyrus {pf:.2f}, nonzero {(v > 0).mean():.2f}", flush=True)
