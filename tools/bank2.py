"""bank2.py: mega2's second distillation block bank (user 12-19: ~10x bank1, every eligible fine scan, no scroll over ~10%).

  bank2.py plan OUT [--per-scroll N (2000)] [--held N (500)] [--seed S (2)] [--block B (512; a multiple of 128)]
  bank2.py build OUT [--workers W (8)] [--shard N (500)] [--ahead K (5)] [--up REPO:PREFIX (verditelabs/mega-distill:d2/bank2)]
                     [--kmin K0 --kmax K1 (whole shards: this builder's share of the plan)]

plan: the sources are tools/sr4pairs.py's (data/sslsources.tsv fine scans of >= 1 um: level 0, or level 1 of a 1.1 um scan; the
0.5 um scans not). Each training scroll gets N blocks (fewer where its papyrus is small), the held scrolls (PHerc0814, PHerc1667)
--held together; a scroll's share is split evenly over its scans. Papyrus candidates come from level 5 of the NAS volcomp copy
(~/nas/volcomp, read only), or of S3 when the NAS lacks the scan. A scan's blocks are z-stratified over its candidates (block i
from the i-th of n equal z-sorted slices). Each block is 512^3 HR voxels on the 128 grid, below zmax, clear of p4h in every Paris 4
scan (sr4pairs.p4h_hits), and passed by build/reserved -r (logged to OUT/boxes.log) before it is planned. OUT/plan.tsv: k name
held level z y x (HR-level voxels), k in a seeded shuffle so every shard mixes the scrolls.

build: each planned block fetched raw from S3 (one curl pool shared by all workers, its size read from OUT/curls each block, 16 if
absent), dropped if under half foreground, stored as OUT/bK.zarr (zarr v2 volcomp q1 128^3 chunks: distill --blocks' form) and
added to OUT/index.tsv (k name held level z y x). Shard j (k in [jN, jN + N)) is tarred in two halves and put to REPO PREFIX/s%03d-0.tar, -1.tar (LFS basic: <= 5 GB a file) when all
its blocks are done (OUT/uploads shards at once, 1 if absent, 3 at most; the blocks removed once tarred, the tar once up); the index goes up after
every shard. Workers start no block more than K
shards past the oldest shard not yet uploaded (local disk ~K x 5 GB), and wait while MemAvailable < 20 GB (recon's re-masks).
Resumable: done blocks (index.tsv), uploaded shards (OUT/up.txt) and dropped blocks (OUT/drop.txt) are skipped."""
import json, os, shutil, subprocess, sys, threading, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sr4pairs as S

HELD = {"PHerc0814", "PHerc1667"}
BS = 512
UPN = 3   # (at most; OUT/uploads (1 if absent) is the number now: recon's dl.ash2txt uploads first, 1 stream while they run, main 12-19)
HFP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hfput2.sh")

def cand(R, rng, want=96):
    """level-5 papyrus voxels (sr4pairs.level5_candidates' rule) from the NAS copy, else S3"""
    p = S.nas_path(R)
    S.NAS = p is not None
    if p: R["nas"] = p
    return S.level5_candidates(R, rng, want=want), ("nas" if p else "s3")

def shape_of(R):
    if R.get("nas"): return S.NasArr(os.path.join(R["nas"], str(R["hl"]))).shape
    return json.loads(subprocess.run(["curl", "-sf", f"{R['url']}/{R['hl']}/.zarray"], capture_output=True, check=True).stdout)["shape"]

def cmd_plan(out, per, nheld, seed):
    os.makedirs(out, exist_ok=True)
    rows = S.sources(set())
    by = {}
    for R in rows: by.setdefault(R["scroll"], []).append(R)
    nh = len(HELD & set(by))
    lines = []
    log = os.path.join(out, "boxes.log")
    for sc, Rs in sorted(by.items()):
        share = (nheld // nh) if sc in HELD else per
        each = [share // len(Rs) + (1 if i < share % len(Rs) else 0) for i in range(len(Rs))]
        for R, n in zip(Rs, each):
            si = rows.index(R)
            c, src = cand(R, np.random.default_rng([seed, si, 5]))
            if c is None or len(c) < 100: print(f"bank2 plan: {R['name']}: no papyrus, skipped", flush=True); continue
            shp = shape_of(R); L0 = 2 ** R["hl"]; f5 = 2 ** (5 - R["hl"])
            c = c[np.argsort(c[:, 0], kind="stable")]
            rng = np.random.default_rng([seed, si])
            got, seen, nrej = 0, set(), {}
            for i in range(n):
                for _ in range(30):
                    ci = min(int((i + rng.random()) / n * len(c)), len(c) - 1)
                    p = c[ci] * f5 + rng.integers(0, f5, 3)
                    o = [int(min(max((p[k] - BS // 2) // 128 * 128, 0), (shp[k] - BS) // 128 * 128)) for k in range(3)]
                    if min(o) < 0 or tuple(o) in seen: nrej["dup"] = nrej.get("dup", 0) + 1; continue
                    b0 = [v * L0 for v in o]; b1 = [(v + BS) * L0 for v in o]
                    if R["zmax"] > 0 and b1[0] > R["zmax"]: nrej["zmax"] = nrej.get("zmax", 0) + 1; continue
                    if S.p4h_hits(R, b0, b1): nrej["p4h"] = nrej.get("p4h", 0) + 1; continue
                    if not S.reserved_ok([f"{R['scroll']} {R['scan']} {b0[0]} {b0[1]} {b0[2]} {b1[0]} {b1[1]} {b1[2]}"], log):
                        nrej["reserved"] = nrej.get("reserved", 0) + 1; continue
                    seen.add(tuple(o)); lines.append((R["name"], int(sc in HELD), R["hl"], *o)); got += 1
                    break
            print(f"bank2 plan: {R['name']} ({'held' if sc in HELD else 'train'}, level {R['hl']}, candidates from {src}): {got} of {n}, "
                  f"rejected {nrej}", flush=True)
    order = np.random.default_rng([seed, 99]).permutation(len(lines))
    with open(os.path.join(out, "plan.tsv.part"), "w") as f:
        for k, j in enumerate(order): f.write("%d\t%s\t%d\t%d\t%d\t%d\t%d\n" % (k, *lines[j]))
    os.replace(os.path.join(out, "plan.tsv.part"), os.path.join(out, "plan.tsv"))
    n = {}
    for l in lines: sc = l[0].split("-")[0]; n[sc] = n.get(sc, 0) + 1
    print("bank2 plan: %d blocks; per scroll %s" % (len(lines), " ".join(f"{k} {v} ({100 * v / len(lines):.1f}%)" for k, v in sorted(n.items()))), flush=True)

class Gate:
    """at most OUT/curls (re-read each acquire, 16 if absent) curls at once"""
    def __init__(self, path): self.p, self.n, self.cv = path, 0, threading.Condition()
    def lim(self):
        try: return max(1, int(open(self.p).read().strip()))
        except Exception: return 16
    def __enter__(self):
        with self.cv:
            while self.n >= self.lim(): self.cv.wait(5)
            self.n += 1
    def __exit__(self, *e):
        with self.cv: self.n -= 1; self.cv.notify_all()

def memavail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576
    return 99

def cmd_build(out, workers, shard, ahead, up, kmin, kmax):
    repo, prefix = up.split(":", 1)
    plan = [l.rstrip("\n").split("\t") for l in open(os.path.join(out, "plan.tsv"))]
    kmax = min(kmax, len(plan)) if kmax > 0 else len(plan)
    assert kmin % shard == 0 and (kmax % shard == 0 or kmax == len(plan)), (kmin, kmax, shard)   # (whole shards a builder)
    urls = {R["name"]: R for R in S.sources(set())}
    idx = os.path.join(out, "index.tsv")
    idxname = "index-%05d.tsv" % kmin   # (one index a builder on HF (the desk's from 0, a vast job's from its kmin); readers concatenate index-*.tsv)
    done = {int(l.split("\t")[0]) for l in open(idx)} if os.path.exists(idx) else set()
    dropf = os.path.join(out, "drop.txt")
    drop = {int(l.split("\t")[0]) for l in open(dropf)} if os.path.exists(dropf) else set()
    upf = os.path.join(out, "up.txt")
    upd = {int(l.split()[0]) for l in open(upf)} if os.path.exists(upf) else set()
    nsh = (kmax + shard - 1) // shard
    for j in range(kmin // shard): upd.add(j)   # (shards below kmin: another builder's)
    lock = threading.Lock()
    gate = Gate(os.path.join(out, "curls"))
    S.FETCH_POOL = None
    hh = os.path.join(out, ".hf_hdr")
    old = os.umask(0o077)
    if os.environ.get("BANK2_HDR"): shutil.copyfile(os.environ["BANK2_HDR"], hh)   # (an "Authorization: Bearer" line: a pod's -S hf file)
    else:
        with open(hh, "w") as f: f.write("Authorization: Bearer %s\n" % open(os.path.expanduser("~/huggingface")).read().strip())
    os.umask(old)
    stats = dict(bytes=0, t0=time.time(), ok=0, drop=0)

    def fetch_chunk(url, k):
        with gate:
            for t in range(4):
                r = subprocess.run(["curl", "-s", "--retry", "3", "-w", "%{http_code}", "-o", "-", f"{url}/{k[0]}/{k[1]}/{k[2]}"], capture_output=True)
                code, body = r.stdout[-3:], r.stdout[:-3]
                if code in (b"404", b"403"): return None
                if code == b"200" and len(body) == 128 ** 3:
                    with lock: stats["bytes"] += len(body)
                    return np.frombuffer(body, np.uint8).reshape(128, 128, 128)
            raise RuntimeError(f"fetch {url}/{k}: http {code}")
    chunk_pool = ThreadPoolExecutor(64)

    def oldest_open():
        for j in range(nsh):
            if j not in upd: return j
        return nsh

    def one(row):
        k = int(row[0]); nm, held, hl = row[1], int(row[2]), int(row[3]); o = [int(v) for v in row[4:7]]
        if k < kmin or k >= kmax or k in done or k in drop or k // shard in upd: return
        while k // shard >= oldest_open() + ahead or memavail_gb() < 20: time.sleep(20)
        R = urls[nm]; url = f"{R['url']}/{hl}"
        ks = [(o[0] // 128 + a, o[1] // 128 + b, o[2] // 128 + d) for a in range(4) for b in range(4) for d in range(4)]
        a = np.zeros((BS,) * 3, np.uint8)
        for kk, c in zip(ks, chunk_pool.map(lambda kk: fetch_chunk(url, kk), ks)):
            if c is not None:
                z, y, x = [(kk[i] * 128 - o[i]) for i in range(3)]
                a[z:z + 128, y:y + 128, x:x + 128] = c
        if (a > 0).mean() < 0.5:
            with lock:
                open(dropf, "a").write(f"{k}\t{nm}\tmasked {(a > 0).mean():.2f}\n"); drop.add(k); stats["drop"] += 1
            return
        S.zarr_write(os.path.join(out, "b%05d.zarr" % k), a, 1.0)
        with lock:
            open(idx, "a").write("\t".join(row[:7]) + "\n"); done.add(k); stats["ok"] += 1

    inflight, ulock = set(), threading.Lock()

    def put(j, names):
        # (two tars a shard, s%03d-0/-1: HF's LFS basic upload takes <= 5 GB a file and a 500-block shard is ~5.5 GB; an older
        # whole-shard tar is unpacked and split)
        whole = os.path.join(out, "s%03d.tar" % j)
        if os.path.exists(whole):
            subprocess.run(["tar", "-xf", whole, "-C", out], check=True); os.remove(whole)
        h = (len(names) + 1) // 2
        parts = [(pi, os.path.join(out, "s%03d-%d.tar" % (j, pi)), pn) for pi, pn in enumerate((names[:h], names[h:]))]
        upp = os.path.join(out, "upparts.txt")
        donep = set(open(upp).read().split()) if os.path.exists(upp) else set()
        for pi, tp, pn in parts:
            if "%d-%d" % (j, pi) in donep or os.path.exists(tp) or not pn: continue
            subprocess.run(["tar", "-cf", tp + ".part", "-C", out] + pn, check=True)
            os.replace(tp + ".part", tp)
        for nm in names:   # (the tars are the copy now: local disk ~1 shard per shard in flight)
            if os.path.exists(os.path.join(out, nm)): shutil.rmtree(os.path.join(out, nm))
        sz = 0
        for pi, tp, pn in parts:
            if "%d-%d" % (j, pi) in donep or not pn: continue
            sz += os.path.getsize(tp)
            for t in range(6):
                r = subprocess.run(["sh", HFP, tp, f"{prefix}/" + os.path.basename(tp), hh, repo], capture_output=True, text=True)
                if r.returncode == 0: break
                print(f"bank2: shard {j}.{pi} upload try {t + 1}: {r.stdout.strip()} {r.stderr.strip()[-200:]}", flush=True); time.sleep(60 * (t + 1))
            else:
                print(f"bank2: shard {j}.{pi}: upload failed 6 times; its tar stays, rerun build to retry", flush=True)
                with lock: inflight.discard(j); stats["failed"] = stats.get("failed", 0) + 1
                return
            os.remove(tp)
            with lock: open(upp, "a").write("%d-%d\n" % (j, pi))
        with lock: open(upf, "a").write(f"{j} {len(names)} {sz} {time.strftime('%H:%M')}\n"); upd.add(j); inflight.discard(j)
        with ulock: subprocess.run(["sh", HFP, idx, f"{prefix}/{idxname}", hh, repo], capture_output=True)
        dt = time.time() - stats["t0"]
        print(f"bank2: shard {j} up ({len(names)} blocks, {sz / 1e9:.1f} GB) {time.strftime('%H:%M')}; S3 {stats['bytes'] / dt / 1e6:.0f} MB/s "
              f"since start, {stats['ok']} ok {stats['drop']} dropped", flush=True)

    def uploader():
        ups = ThreadPoolExecutor(UPN)
        while True:
            if oldest_open() >= nsh or stats.get("failed"): break
            for j in range(oldest_open(), nsh):
                if j in upd or j in inflight: continue
                try: un = min(UPN, max(1, int(open(os.path.join(out, "uploads")).read().strip())))
                except Exception: un = 1
                if len(inflight) >= un: break
                ks = range(j * shard, min((j + 1) * shard, kmax))
                if not all(k in done or k in drop for k in ks): continue
                with lock: inflight.add(j)
                ups.submit(put, j, ["b%05d.zarr" % k for k in ks if k in done])
            time.sleep(20)
        ups.shutdown(wait=True)

    ut = threading.Thread(target=uploader, daemon=True); ut.start()
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, plan))
    ut.join()
    os.remove(hh)
    print(f"bank2: build done {time.strftime('%H:%M')}: {len(done)} blocks, {len(drop)} dropped, {len(upd)} of {nsh} shards up", flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(k, d): return a[a.index(k) + 1] if k in a else d
    if a[:1] == ["plan"]:
        BS = int(opt("--block", 512)); assert BS % 128 == 0, BS
        cmd_plan(a[1], int(opt("--per-scroll", 2000)), int(opt("--held", 500)), int(opt("--seed", 2)))
    elif a[:1] == ["build"]: cmd_build(a[1], int(opt("--workers", 8)), int(opt("--shard", 500)), int(opt("--ahead", 5)),
                                       opt("--up", "verditelabs/mega-distill:d2/bank2"), int(opt("--kmin", 0)), int(opt("--kmax", 0)))
    else: sys.exit(__doc__)
