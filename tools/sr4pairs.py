"""sr4pairs.py: sr4's training pairs (mega2 S0, docs/plan-mega2.md): a 9 um-like input of 64^3 voxels and its 2.4 um target on the 4x grid
(256^3, the input's voxel split 4 ways a side), two kinds:

  deg   real ~2.4 um crops (allowed fine scans, data/sslsources.tsv fine=1) through M1's degradation (tools/degrade.py downscale,
        data/degmodel-v1.json) to 9.362 um; the target is the crop resampled (trilinear) onto the 9.362 / 4 um grid of that input.
  real  the registered 9 / 2.4 um bulk regions (tools/regions.py's table): `mega pair --teacher none` (CT only, CPU) through
        tools/bulkpairs.sh writes ct9 (384^3 fixed voxels) and K sub-windows of 64^3 fixed voxels with the moving scan's CT on the 4x
        grid; each sub-window becomes a pair (input: ct9's sub-window, real 8.64 or 9.362 um; target: subNN_ct2).

Split: every pair of a held-out scroll (HELD: PHerc0814 and PHerc1667, the ink harness's scrolls, so sr4's held-out numbers and the ink
harness both stay clean) is 'held', the rest 'train'. Every box read is checked by build/reserved -r (the prize's rule) and logged to
OUT/boxes.log before it is fetched; the Paris 4 harness band (sslsources zex) and each scan's zmax are excluded when sampling.

  sr4pairs.py deg OUT [--per-scan N (40)] [--seed S (1)] [--scans S1,S2,...] [--workers W (6)] [--nas [--hr-src s3|nas] [--hr-q Q (1)]]
                (--nas: crops from the NAS volcomp copies (NAS_VOLCOMP; read only), z-stratified over each scan's
                 papyrus, the held scrolls skipped, p4h kept out of every Paris 4 scan, hr written as volcomp at Q; sr4 r2.
                 --hr-src s3 (default): the HR box raw from S3, SR4_FETCH_THREADS (8) curls at once over all W workers; nas: the
                 NAS's lossy copy)
  sr4pairs.py real OUT BULKDIR        (BULKDIR: tools/bulkpairs.sh's output, run with C=none GPURUN='nice -n 19')
  sr4pairs.py index OUT               (OUT/index.tsv: name split kind scroll scan lr_um hr_um, one line a pair)
  sr4pairs.py vc Q BULKDIR            (BULKDIR's ct9 / subNN_ct2 .u8.zst -> volcomp .zarr: ct9 lossless, ct2 at Q; real reads either)

A pair: OUT/<kind>/<name>/lr.u8.zst (64^3), hr.u8.zst (256^3) (zstd frames of u8, C order z y x) and meta.json (its boxes, um, seed).
Run on the desk under nice 19, from the mega checkout (build/reserved). Never reads a reserved box: the check runs before the fetch."""
import json, math, os, shutil, subprocess, sys, time
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HELD = {"PHerc0814", "PHerc1667"}
N_LR, F = 64, 4
TRANSFORMS = MEGA_DATA + "/transforms"

def zst_write(path, a):
    from numcodecs import Zstd
    with open(path + ".part", "wb") as f:
        f.write(Zstd(level=9).encode(np.ascontiguousarray(a, dtype=np.uint8)))
    os.replace(path + ".part", path)

def zst_read(path, shape):
    from numcodecs import Zstd
    return np.frombuffer(Zstd().decode(open(path, "rb").read()), np.uint8).reshape(shape)

def u8_read(base, shape):
    """BASE.u8.zst, or BASE.zarr (volcomp, after `sr4pairs.py vc`) when the .zst is gone"""
    if os.path.exists(base + ".u8.zst"): return zst_read(base + ".u8.zst", shape)
    import zarr, vccodec  # noqa: F401 (registers the volcomp codec)
    a = zarr.open_array(base + ".zarr", mode="r")[:]
    assert a.shape == tuple(shape), (base, a.shape, shape)
    return a

def zarr_write(path, a, q):
    import shutil, zarr, vccodec
    if os.path.exists(path + ".part"): shutil.rmtree(path + ".part")
    z = zarr.open_array(path + ".part", mode="w", shape=a.shape, chunks=(128,) * 3, dtype="u1", zarr_format=2,
                        compressor=vccodec.Volcomp(q), fill_value=0)
    z[:] = a
    os.replace(path + ".part", path)

def cmd_vc(q, bulk):
    """BULKDIR's ct9.u8.zst (lossless: the input) and subNN_ct2.u8.zst (at Q, like the pairs' hr) -> .zarr (volcomp), read back;
    each .zst removed (exact path) only when its zarr is exact (Q 0) or >= 40 dB (Q >= 1)"""
    tb = ta = bad = 0
    for r in sorted(os.listdir(bulk)):
        pj = os.path.join(bulk, r, "pair.json")
        if not os.path.exists(pj): continue
        P = json.load(open(pj)); R = P["R"]; H = P["sub"] * P["fine"]
        todo = [("ct9", (R,) * 3, 0.0)] + [(f"sub{k:02d}_ct2", (H,) * 3, q) for k in range(len(P["subs_zyx"]))]
        line = []
        for nm, shp, qq in todo:
            base = os.path.join(bulk, r, nm)
            if not os.path.exists(base + ".u8.zst"): continue
            a = zst_read(base + ".u8.zst", shp)
            zarr_write(base + ".zarr", a, qq)
            import zarr
            b = zarr.open_array(base + ".zarr", mode="r")[:]
            e = a.astype(np.float64) - b; mse = (e * e).mean(); psnr = 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
            n0 = os.path.getsize(base + ".u8.zst")
            n1 = sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(base + ".zarr") for f in fs)
            if (mse == 0) if qq == 0 else psnr >= 40: os.remove(base + ".u8.zst"); tb += n0; ta += n1
            else: bad += 1; line.append(f"{nm} KEPT {psnr:.1f} dB")
        print(f"sr4pairs vc: {r}: {len(todo)} arrays{' | ' + ' | '.join(line) if line else ''}", flush=True)
    print(f"sr4pairs vc: {tb / 1e9:.2f} GB -> {ta / 1e9:.2f} GB, {bad} kept")

def reserved_ok(lines, log):
    """lines: 'SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1' (level-0 voxels of SCAN); True when none is reserved (build/reserved -r)"""
    r = subprocess.run([os.path.join(ROOT, "build/reserved"), "-r", "-t", os.path.join(ROOT, "data/reserved.tsv"), "-l", log, "-"],
                       input="\n".join(lines) + "\n", text=True, capture_output=True)
    if r.returncode == 2: raise RuntimeError("reserved: " + r.stderr.strip())
    return r.returncode == 0

FETCH_THREADS = int(os.environ.get("SR4_FETCH_THREADS", "8"))   # (curls per box; deg --nas --hr-src s3: curls in all, one pool shared)
FETCH_POOL = None
FETCHED = [0]                                                     # (bytes fetch_box read: the S3 rate --nas prints)

class _nullpool:
    """the shared pool in a with statement, not shut down at its end"""
    def __init__(self, p): self.p = p
    def __enter__(self): return self.p
    def __exit__(self, *e): return False

def fetch_box(url, z0, y0, x0, n, c=128):
    """the u8 box [z0, z0 + n)^3 (n per axis: a tuple) of the raw-chunked (compressor null) zarr v2 array at url; absent chunks 0"""
    out = np.zeros(n, np.uint8)
    o = (z0, y0, x0)
    ks = [(a, b, d) for a in range(z0 // c, (z0 + n[0] - 1) // c + 1) for b in range(y0 // c, (y0 + n[1] - 1) // c + 1)
          for d in range(x0 // c, (x0 + n[2] - 1) // c + 1)]
    def one(k):
        for t in range(4):
            r = subprocess.run(["curl", "-s", "--retry", "3", "-w", "%{http_code}", "-o", "-", f"{url}/{k[0]}/{k[1]}/{k[2]}"], capture_output=True)
            code, body = r.stdout[-3:], r.stdout[:-3]
            if code in (b"404", b"403"): return k, None
            if code == b"200" and len(body) == c ** 3: FETCHED[0] += len(body); return k, np.frombuffer(body, np.uint8).reshape(c, c, c)
        raise RuntimeError(f"fetch {url}/{k}: http {code} {len(body)} bytes")
    with (ThreadPoolExecutor(FETCH_THREADS) if FETCH_POOL is None else _nullpool(FETCH_POOL)) as ex:
        for k, a in ex.map(one, ks):
            if a is None: continue
            lo = [max(k[i] * c, o[i]) for i in range(3)]; hi = [min(k[i] * c + c, o[i] + n[i]) for i in range(3)]
            out[lo[0] - o[0]:hi[0] - o[0], lo[1] - o[1]:hi[1] - o[1], lo[2] - o[2]:hi[2] - o[2]] = \
                a[lo[0] - k[0] * c:hi[0] - k[0] * c, lo[1] - k[1] * c:hi[1] - k[1] * c, lo[2] - k[2] * c:hi[2] - k[2] * c]
    return out

# --nas: the NAS mirror (NAS_ROOT/<scroll>/volumes/<scan>-<um>um-*.zarr, OME-Zarr v3, read only: never written), its levels sharded
# (sharding_indexed, index at the end: u64 offset + u64 size per inner chunk, then a crc32c) with volcomp inner chunks of 128^3
NAS_ROOT = os.environ.get("NAS_VOLCOMP", MEGA_DATA + "/volcomp")

class NasArr:
    """one level of a NAS volcomp array: shape, and box() like fetch_box (absent chunks 0)"""
    def __init__(self, path):
        import vccodec
        d = json.load(open(os.path.join(path, "zarr.json")))
        self.path, self.shape = path, d["shape"]
        c = d["codecs"][0]
        assert c["name"] == "sharding_indexed" and c["configuration"].get("index_location", "end") == "end", path
        self.ish = c["configuration"]["chunk_shape"]; self.ssh = d["chunk_grid"]["configuration"]["chunk_shape"]
        assert self.ish == [128] * 3 and all(s % 128 == 0 for s in self.ssh), (path, self.ish, self.ssh)
        self.per = [s // 128 for s in self.ssh]
        self.vc = vccodec.Volcomp()
    def chunk(self, k):
        s = [k[i] // self.per[i] for i in range(3)]; j = [k[i] % self.per[i] for i in range(3)]
        p = os.path.join(self.path, "c", str(s[0]), str(s[1]), str(s[2]))
        try: f = open(p, "rb")
        except FileNotFoundError: return None
        with f:
            ni = self.per[0] * self.per[1] * self.per[2]
            f.seek(-(16 * ni + 4), 2)
            ix = np.frombuffer(f.read(16 * ni), "<u8").reshape(ni, 2)
            off, nb = ix[(j[0] * self.per[1] + j[1]) * self.per[2] + j[2]]
            if off == 0xFFFFFFFFFFFFFFFF: return None
            f.seek(int(off)); b = f.read(int(nb))
        return self.vc.decode(b).reshape(128, 128, 128)
    def box(self, z0, y0, x0, n, c=128):
        out = np.zeros(n, np.uint8); o = (z0, y0, x0)
        ks = [(a, b, d) for a in range(z0 // c, (z0 + n[0] - 1) // c + 1) for b in range(y0 // c, (y0 + n[1] - 1) // c + 1)
              for d in range(x0 // c, (x0 + n[2] - 1) // c + 1)]
        for k in ks:
            a = self.chunk(k)
            if a is None: continue
            lo = [max(k[i] * c, o[i]) for i in range(3)]; hi = [min(k[i] * c + c, o[i] + n[i]) for i in range(3)]
            out[lo[0] - o[0]:hi[0] - o[0], lo[1] - o[1]:hi[1] - o[1], lo[2] - o[2]:hi[2] - o[2]] = \
                a[lo[0] - k[0] * c:hi[0] - k[0] * c, lo[1] - k[1] * c:hi[1] - k[1] * c, lo[2] - k[2] * c:hi[2] - k[2] * c]
        return out

def nas_path(S):
    """the NAS zarr of S (scroll, scan, um): the one volume named <scan>-<um formatted 3 places>um-...; None if absent"""
    d = os.path.join(NAS_ROOT, S["scroll"], "volumes")
    if not os.path.isdir(d): return None
    m = [v for v in sorted(os.listdir(d)) if v.startswith(f"{S['scan']}-{S['um']:.3f}um")]
    return os.path.join(d, m[0]) if len(m) == 1 else None

# p4h (Paris 4's ink-eval box) stays out of sr4's training in every Paris 4 scan (user 12-19, sr4 r2): the slab P4H_Z +-512 of
# 20260411134726, and of the other scans every box whose registered (NAS transforms, affine) z range meets that slab +-768
P4H_REF = "20260411134726"
def p4h_hits(S, b0, b1):
    if S["scroll"] != "PHercParis4": return False
    if S["scan"] == P4H_REF: zl, zh = b0[0], b1[0]; g = 512
    else:
        t = json.load(open(os.path.join(NAS_ROOT, "PHercParis4", "transforms", f"{S['scan']}_to_{P4H_REF}", "transform.json")))
        M = np.array(t["transformation_matrix"])
        zs = [M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + M[2, 3] for z in (b0[0], b1[0]) for y in (b0[1], b1[1]) for x in (b0[2], b1[2])]
        zl, zh = min(zs), max(zs); g = 768
    return zh > P4H_Z[0] - g and zl < P4H_Z[1] + g

def fine_grid_sep(hr, s):
    """fine_grid, separably (trilinear = three 1-D linear passes on the product grid; mode nearest = clamped indices): ~25x faster,
    equal up to f32 rounding (a rare +-1 after rint)"""
    g = (np.arange(N_LR * F) + 0.5) * s / F - 0.5
    a = hr.astype(np.float32)
    for ax in range(3):
        n = a.shape[ax]; gc = np.clip(g, 0, n - 1)
        i0 = np.minimum(np.floor(gc).astype(np.int64), n - 2) if n > 1 else np.zeros(len(g), np.int64)
        w = (gc - i0).astype(np.float32)
        sh = [1, 1, 1]; sh[ax] = len(g); w = w.reshape(sh)
        a = np.take(a, i0, axis=ax) * (1 - w) + np.take(a, np.minimum(i0 + 1, n - 1), axis=ax) * w
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)

def fine_grid(hr, s):
    """hr (an HR crop) resampled at the 4x grid of its degraded input: fine point k at HR coordinate (k + 1/2) s / 4 - 1/2"""
    from scipy.ndimage import map_coordinates
    g = (np.arange(N_LR * F) + 0.5) * s / F - 0.5
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    return np.clip(np.rint(map_coordinates(hr.astype(np.float32), [zz, yy, xx], order=1, mode="nearest")), 0, 255).astype(np.uint8)

# MEGA_P4HOLD=1: the old Paris 4 hold-outs (its other scans, the harness band = sslsources zex, p4h's z +-512). Default off: user
# 12-18, "lets only hold out the 1/3 of the ink prize scrolls. literally everything else is fair game" - the reserved third
# (build/reserved -r, zmax) is the only exclusion; Paris 4 scores are optimistic.
P4HOLD = os.environ.get("MEGA_P4HOLD", "0") == "1"
P4H_Z = (64512, 65024)   # p4h ink-eval box z, level 0 of PHercParis4 20260411134726

def sources(only):
    rows = []
    for ln in open(os.path.join(ROOT, "data/sslsources.tsv")):
        if ln.startswith("#"): continue
        f = ln.rstrip("\n").split("\t")
        name, scroll, scan, um, url, zmax, zex0, zex1, fine = f[0], f[1], f[2], float(f[3]), f[6], int(f[9]), int(f[10]), int(f[11]), f[12]
        if fine != "1" or um < 1.0: continue        # (the 0.5 um scans: skipped)
        # (the p4h / harness rule covers Paris 4's physical region, so the other Paris 4 scans are out wholly until registered to
        # 20260411134726 - as distill; main 12-18. Pairs made before this rule: 79 of them, see P4H below)
        if P4HOLD and scroll == "PHercParis4" and scan != "20260411134726": continue
        if only and name not in only and scroll not in only: continue
        hl = 0 if um > 2.0 else 1                    # HR level: level 0, or level 1 of a 1.129 um scan (2.258 um)
        rows.append(dict(name=name, scroll=scroll, scan=scan, um=um, url=url, zmax=zmax, zex=(zex0, zex1) if P4HOLD else (0, 0), hl=hl))
    return rows

def level5_candidates(S, rng, want=16, c=128):
    """papyrus-ish level-5 voxels (over the median of the foreground) of `want` random non-empty level-5 chunks of the scan (S3,
    raw chunks; ~2 MB each), z below zmax: the crop centres' pool"""
    u = f"{S['url']}/5"
    if NAS: A5 = NasArr(os.path.join(S["nas"], "5")); sh = A5.shape
    else: sh = json.loads(subprocess.run(["curl", "-sf", u + "/.zarray"], capture_output=True, check=True).stdout)["shape"]
    zl = min(sh[0], S["zmax"] // 32)
    ks = [(a, b, d) for a in range(0, (zl + c - 1) // c) for b in range(0, (sh[1] + c - 1) // c) for d in range(0, (sh[2] + c - 1) // c)]
    rng.shuffle(ks)
    got = []
    for k in ks:
        n = [min(c, sh[i] - k[i] * c) for i in range(3)]
        a = A5.box(k[0] * c, k[1] * c, k[2] * c, tuple(n)) if NAS else fetch_box(u, k[0] * c, k[1] * c, k[2] * c, tuple(n))
        if (a > 0).mean() > 0.2: got.append((k, a))
        if len(got) >= want: break
    if not got: return None
    thr = np.percentile(np.concatenate([a[a > 0] for _, a in got]), 50)
    pts = [np.argwhere(a > thr) + np.array(k) * c for k, a in got]
    p = np.concatenate(pts)
    return p[p[:, 0] < zl]

NAS = False      # --nas: read NAS_ROOT's volcomp copies, not S3; skip the held scrolls; p4h out; hr at volcomp HRQ; z-stratified
HRQ = 1.0
HRSRC = "s3"     # --nas --hr-src s3: crop positions from the NAS (level 5), the HR box raw from S3 (the NAS is q8 at level 0, q4 at
                 # level 1: ~37 dB to the raw scan, main 12-19); nas: the NAS box (fast; meta hr_src says which, to weight or drop later)

def cmd_deg(out, per, seed, only, workers):
    model = json.load(open(os.path.join(ROOT, "data/degmodel-v1.json")))
    os.makedirs(os.path.join(out, "deg"), exist_ok=True)
    log = os.path.join(out, "boxes.log")
    for si, S in enumerate(sources(only)):
        hr_um = S["um"] * 2 ** S["hl"]; s = degrade.VS / hr_um
        H = int(math.ceil(N_LR * s)) + 1                   # (the HR side whose plain() resample gives >= 64 and covers the 4x grid)
        url = f"{S['url']}/{S['hl']}"
        if NAS:
            if S["scroll"] in HELD: continue               # (sr4's held split stays r1's: these scrolls add nothing)
            S["nas"] = nas_path(S)
            if not S["nas"]: print(f"sr4pairs deg: {S['name']}: not on the NAS, skipped", flush=True); continue
            A = NasArr(os.path.join(S["nas"], str(S["hl"]))); shp = A.shape
        else: shp = json.loads(subprocess.run(["curl", "-sf", url + "/.zarray"], capture_output=True, check=True).stdout)["shape"]
        f5 = 2 ** (5 - S["hl"])                            # level-5 voxel -> HR-level voxels
        cand = level5_candidates(S, np.random.default_rng([seed, si, 5]), want=64 if NAS else 16)
        if cand is None: print(f"sr4pairs deg: {S['name']}: no foreground at level 5", flush=True); continue
        L0 = 2 ** S["hl"]
        cz = (cand[:, 0] * f5 + f5 // 2) * L0
        ok = (cz < S["zmax"] - H * L0) & ~((cz >= S["zex"][0] - H * L0) & (cz < S["zex"][1] + H * L0) & (S["zex"][1] > 0))
        # (and p4h's z, 64512-65024 of 20260411134726, with the 512 guard: sslsources' zex is the harness band only - two pairs,
        # -0005 and -0020, were cut from that z before this, 12-18)
        if P4HOLD and S["name"] == "PHercParis4-20260411134726": ok &= ~((cz >= P4H_Z[0] - 512 - H * L0) & (cz < P4H_Z[1] + 512 + H * L0))
        cand = cand[ok]
        if NAS: cand = cand[np.argsort(cand[:, 0], kind="stable")]   # (crop i from the i-th of `per` equal slices: z-stratified)
        rng = np.random.default_rng([seed, si])
        split = "held" if S["scroll"] in HELD else "train"
        jobs = []
        for i in range(per):
            nm = f"{S['name']}-{i:04d}"
            d = os.path.join(out, "deg", nm)
            if os.path.exists(os.path.join(d, "meta.json")): continue
            for _ in range(20):
                ci = int((i + rng.random()) / per * len(cand)) if NAS else int(rng.integers(len(cand)))
                p = cand[min(ci, len(cand) - 1)] * f5 + rng.integers(0, f5, 3)
                o = [int(min(max(p[k] - H // 2, 0), shp[k] - H)) for k in range(3)]
                if H <= 256: o = [min((o[k] // 128) * 128 + int(rng.integers(0, 257 - H)), shp[k] - H) for k in range(3)]   # (2^3 chunks)
                b0 = [v * L0 for v in o]; b1 = [(v + H) * L0 for v in o]
                if b1[0] > S["zmax"] or (S["zex"][1] > 0 and b1[0] > S["zex"][0] and b0[0] < S["zex"][1]): continue
                if NAS and p4h_hits(S, b0, b1): continue
                if reserved_ok([f"{S['scroll']} {S['scan']} {b0[0]} {b0[1]} {b0[2]} {b1[0]} {b1[1]} {b1[2]}"], log): break
            else:
                print(f"sr4pairs: {nm}: no box", flush=True); continue
            jobs.append((nm, d, o, b0, b1, int(rng.integers(1 << 31))))
        def build(j):
            nm, d, o, b0, b1, sd = j
            hr = A.box(*o, (H, H, H)) if NAS and HRSRC == "nas" else fetch_box(url, *o, (H, H, H))
            if (hr > 0).mean() < 0.6: return nm, "mostly masked"
            lr = degrade.downscale(hr, hr_um, model, np.random.default_rng(sd))[:N_LR, :N_LR, :N_LR]
            if lr.shape != (N_LR,) * 3: return nm, f"lr {lr.shape}"
            os.makedirs(d, exist_ok=True)
            zst_write(os.path.join(d, "lr.u8.zst"), lr)
            if NAS: zarr_write(os.path.join(d, "hr.zarr"), fine_grid_sep(hr, s), HRQ)
            else: zst_write(os.path.join(d, "hr.u8.zst"), fine_grid(hr, s))
            json.dump(dict(kind="deg", split=split, scroll=S["scroll"], scan=S["scan"], lr_um=degrade.VS, hr_um=degrade.VS / F, src_um=hr_um,
                           level=S["hl"], hr_box_l0=[*b0, *b1], seed=sd, model="degmodel-v1",
                           **(dict(src="nas", hr_src=HRSRC, hr_q=HRQ) if NAS else {})), open(os.path.join(d, "meta.json"), "w"))
            return nm, "ok"
        n = {}; t0 = time.time(); f0 = FETCHED[0]
        with ThreadPoolExecutor(workers) as ex:
            for nm, r in ex.map(build, jobs):
                n[r] = n.get(r, 0) + 1
        dt = max(time.time() - t0, 1e-3)
        print(f"sr4pairs deg: {S['name']} ({split}, {hr_um:.3f} um, H {H}): {n} in {dt:.0f} s"
              + (f", S3 {(FETCHED[0] - f0) / dt / 1e6:.1f} MB/s" if FETCHED[0] > f0 else "") + f" {time.strftime('%H:%M')}", flush=True)

def cmd_real(out, bulk):
    os.makedirs(os.path.join(out, "real"), exist_ok=True)
    for r in sorted(os.listdir(bulk)):
        pj = os.path.join(bulk, r, "pair.json")
        if not os.path.exists(pj): continue
        P = json.load(open(pj)); R, FS, FF = P["R"], P["sub"], P["fine"]
        if FS != N_LR or FF != F: print(f"sr4pairs real: {r}: sub {FS} fine {FF}, skipped"); continue
        if not reserved_ok([l for l in open(os.path.join(bulk, r, "boxes.txt")).read().splitlines() if l.strip()], os.path.join(out, "boxes.log")):
            print(f"sr4pairs real: {r}: RESERVED, skipped"); continue
        ct9 = u8_read(os.path.join(bulk, r, "ct9"), (R, R, R))
        import glob, re
        tf = glob.glob(os.path.join(TRANSFORMS, P["scroll"], "transforms", f"{P['moving']}_to_{P['fixed']}", "transform.json"))
        lum = float(re.search(r"-([0-9.]+)um-", json.load(open(tf[0]))["fixed_volume"]).group(1)) if tf else None
        if lum is None: print(f"sr4pairs real: {r}: no transform for the fixed scan's um, skipped"); continue
        split = "held" if P["scroll"] in HELD else "train"
        for k, so in enumerate(P["subs_zyx"]):
            nm = f"{r}-s{k:02d}"; d = os.path.join(out, "real", nm)
            if os.path.exists(os.path.join(d, "meta.json")): continue
            os.makedirs(d, exist_ok=True)
            zst_write(os.path.join(d, "lr.u8.zst"), ct9[so[0]:so[0] + FS, so[1]:so[1] + FS, so[2]:so[2] + FS])
            hb = os.path.join(bulk, r, f"sub{k:02d}_ct2")
            if os.path.exists(os.path.join(d, "hr.u8.zst")) or os.path.exists(os.path.join(d, "hr.zarr")): pass
            elif os.path.exists(hb + ".u8.zst"): os.link(hb + ".u8.zst", os.path.join(d, "hr.u8.zst"))
            else: shutil.copytree(hb + ".zarr", os.path.join(d, "hr.zarr"), copy_function=os.link)
            json.dump(dict(kind="real", split=split, scroll=P["scroll"], scan=P["fixed"], moving=P["moving"], lr_um=lum, hr_um=lum / F if lum else None,
                           region=r, sub_zyx=so, centre_zyx=P["centre_zyx"], R=R), open(os.path.join(d, "meta.json"), "w"))
        print(f"sr4pairs real: {r} ({split}): {len(P['subs_zyx'])} pairs", flush=True)

def cmd_index(out):
    with open(os.path.join(out, "index.tsv.part"), "w") as f:
        f.write("#name\tsplit\tkind\tscroll\tscan\tlr_um\thr_um\tdir\n")
        for kind in ("deg", "real"):
            d = os.path.join(out, kind)
            if not os.path.isdir(d): continue
            for nm in sorted(os.listdir(d)):
                mp = os.path.join(d, nm, "meta.json")
                if not os.path.exists(mp): continue
                m = json.load(open(mp))
                f.write(f"{nm}\t{m['split']}\t{kind}\t{m['scroll']}\t{m['scan']}\t{m['lr_um']}\t{m['hr_um']}\t{os.path.join(d, nm)}\n")
    os.replace(os.path.join(out, "index.tsv.part"), os.path.join(out, "index.tsv"))
    n = {}
    for l in open(os.path.join(out, "index.tsv")):
        if not l.startswith("#"): f = l.split("\t"); n[(f[1], f[2])] = n.get((f[1], f[2]), 0) + 1
    print("sr4pairs index:", {f"{a}/{b}": v for (a, b), v in sorted(n.items())})

if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(k, d):
        return a[a.index(k) + 1] if k in a else d
    if a[:1] == ["deg"]:
        only = set(opt("--scans", "").split(",")) - {""}
        NAS = "--nas" in a; HRQ = float(opt("--hr-q", 1)); HRSRC = opt("--hr-src", "s3")
        assert HRSRC in ("s3", "nas"), HRSRC
        if NAS and HRSRC == "s3": FETCH_POOL = ThreadPoolExecutor(FETCH_THREADS)   # (at most FETCH_THREADS curls at once, all workers)
        cmd_deg(a[1], int(opt("--per-scan", 40)), int(opt("--seed", 1)), only, int(opt("--workers", 6)))
    elif a[:1] == ["real"]: cmd_real(a[1], a[2])
    elif a[:1] == ["index"]: cmd_index(a[1])
    elif a[:1] == ["vc"]: cmd_vc(float(a[1]), a[2])
    else: sys.exit(__doc__)
