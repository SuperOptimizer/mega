"""slabs.py WORK CT_LEVEL_DIR UMB PHASE.i16.zst PD PH PW [ZA ZB]: phisolve over a whole scroll, slab by slab, in one S. Slabs of N z nodes start every P nodes
(N 16, P 12). The even ones are solved alone; each odd one is then solved held (phisolve PIN) to its two finished neighbours at the nodes 2 and 3 in from their
edges, so S has no step in z and what two neighbours disagree about is spread over the slab between them. Resumable: a slab with S.npy is done; one solve at a time.
NPREP (8): processes of ctnormals (about 0.7 GB each, beside a solve's 23 GB). A step waits while under MINMEM (40) GB are free. After LATE (epoch seconds): cores CORES2, 8 threads, and the next slab is prepared only once the last is solved.
Env: DZ (8), NT (1024), DR (3), RMAX (1560), CORES (taskset list), ROWS=1: CT ridge rows (ridgesheets, ridgegroup, denserows), VOID=1: ctvoids; the rest (WN, KT, ...) reaches phisolve.
BLOCK="A B": slabs A..B only (both even), in WORK/bAAA_BBB; the CT directions are kept for the sweeps.
MODE sweep (after the slabs): SWEEPS (3) passes over the block that make the slabs agree: windows of N nodes shifted by half a slab, then on the slabs, by turns, each solved again from the current
whole (phisolve INIT, WARM) with its two outer nodes at either inner end held to it. Resumable by window (state.json); BLOCK/S.npy is the current whole, pN.npy the whole after pass N (p0: only pinned).
MODE join: WORK/S.f32 [nodes][NT][NR] from the finished slabs (even slabs' own nodes, the odd ones between them) and WORK/grid.txt; reports the steps at the joints."""
import sys, os, subprocess, time, numpy as np
a = sys.argv; W, CT, UMB, PZ = a[1:5]; PD, PH, PW = map(int, a[5:8]); ZA = int(a[8]) if len(a) > 8 else 872; ZB = int(a[9]) if len(a) > 9 else 8104; E = os.environ; H = os.path.dirname(os.path.abspath(__file__))
DZ, NT, DR, RMAX, N, P = int(E.get("DZ", "8")), int(E.get("NT", "1024")), float(E.get("DR", "3")), float(E.get("RMAX", "1560")), int(E.get("N", "16")), int(E.get("P", "12")); NR = int(RMAX / DR) + 1
os.makedirs(W, exist_ok=True); late = lambda: time.time() > float(E.get("LATE", "inf"))
nz = (ZB - ZA) // DZ + 1; K = max(1, (nz - N + P - 1) // P + 1); K += 1 - K % 2; nz = (K - 1) * P + N; ZB = ZA + (nz - 1) * DZ   # (an odd count, the last one an even slab: the end moves up)
assert ZB // 2 < PD, 'the slabs run past the phase'
z0 = lambda k: ZA + k * P * DZ; z1 = lambda k: min(z0(k) + (N - 1) * DZ, ZB); d = lambda k: f"{W}/s{k:03d}"; done = lambda k: os.path.exists(f"{d(k)}/S.npy")
def run(k, *c, **e):
    n = 8 if late() else int(E.get("NCORE", "8")); C = ["taskset", "-c", E.get("CORES2" if late() else "CORES", "24-31"), "nice", "-n", "19", sys.executable]; e = {"NP": min(n, int(E.get("NPREP", "8"))) if c[0] == "ctnormals.py" else n, "NTH": n, "MKL_NUM_THREADS": n, "OMP_NUM_THREADS": n if c[0] == "phisolve.py" else 1, **e}
    while (av := int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6) < float(E.get("MINMEM", "40")): print(f"{time.strftime('%H:%M')} waiting: {av:.0f} GB free", flush=True); time.sleep(60)
    with open(f"{d(k)}.log", "a") as f: subprocess.run(C + [f"{H}/{c[0]}"] + [str(x) for x in c[1:]], env={**E, **{x: str(y) for x, y in e.items()}}, stdout=f, stderr=subprocess.STDOUT, check=True)
g_ = lambda k: (z0(k), z1(k), DZ, NT, DR, RMAX)
def prep(k):   # the slab's phase, the CT's directions (and rows, runs)
    T = d(k) + "/"; a_, b_ = z0(k), z1(k)
    if os.path.exists(T + "prep.ok"): return 0
    t = time.time(); os.makedirs(d(k), exist_ok=True); open(f"{d(k)}.log", "w").close()
    run(k, "phslab.py", PZ, PD, PH, PW, a_ // 2, (b_ - a_) // 2 + 1, T + "ph.npy"); run(k, "ctnormals.py", CT, UMB, T + "n.npz", *g_(k), Z0CT=a_ - 20, Z1CT=min(b_ + 21, 2 * PD))
    if E.get("ROWS") == "1":
        u = np.loadtxt(UMB); lo = [max(int(np.interp([a_, b_], u[:, 0], u[:, j]).min() - RMAX), 0) for j in (1, 2)]; n = int(2 * RMAX + 60)
        run(k, "ridgesheets.py", CT, UMB, a_ - 4, *lo, b_ - a_ + 8, n, n, T + "rs", NOZ=1, RMAX=RMAX - 10); run(k, "ridgegroup.py", T + "rs/sheets.npz", T + "rg", SMAX=30, FUSE=5); run(k, "denserows.py", T + "rg/sheets.npz", T + "rows.npz")
    if E.get("VOID") == "1": run(k, "ctvoids.py", CT, UMB, T + "v.npz", *g_(k))
    open(T + "prep.ok", "w").close(); return time.time() - t
def slab(k, tp):
    t = time.time(); T = d(k) + "/"; a_, b_ = z0(k), z1(k); e = {"NORM": T + "n.npz", "NOPH": 1, "TRAIN": "s", "RMAX": RMAX, "DZ": DZ, "NT": NT, "DR": DR, "VOID": T + "v.npz" if E.get("VOID") == "1" else ""}
    if E.get("ROWS") == "1": e.update(SHEETS=T + "rows.npz", WS=3)
    if k % 2: e["PIN"] = f"{d(k - 1)}:{z0(k)},{z0(k) + DZ} {d(k + 1)}:{z0(k + 1) + 2 * DZ},{z0(k + 1) + 3 * DZ}"
    run(k, "phisolve.py", T + "ph.npy", a_ // 2, UMB, "-", "-", a_, 0, 0, T + "o", a_, b_, **e); os.replace(T + "o/grid.txt", T + "grid.txt"); os.replace(T + "o/report.txt", T + "report.txt")
    if BL and os.path.exists(T + "n.npz"): os.replace(T + "n.npz", T + "dirs.npz")
    for f in ("ph.npy", "n.npz", "v.npz", "rows.npz", "rs/sheets.npz", "rs/rows.npz", "rg/sheets.npz", "o/conflict_rows.npy", "prep.ok"):
        if os.path.exists(T + f): os.remove(T + f)
    os.replace(T + "o/S.npy", T + "S.npy"); print(f"{time.strftime('%H:%M')} slab {k} of {K}, z {a_}..{b_}: prepared in {tp:.0f} s, solved in {time.time() - t:.0f} s; " + "; ".join(l.strip() for l in open(T + "report.txt") if "phi: det" in l), flush=True)
BL = list(map(int, E["BLOCK"].split())) if E.get("BLOCK") else None
if E.get("MODE", "solve") == "solve":
    ks = [int(x) for x in E["ONLY"].split()] if E.get("ONLY") else [k for k in range(0, K, 2)] + [k for k in range(1, K, 2)]
    ks = [k for k in ks if not BL or BL[0] <= k <= BL[1]]; ks = [k for k in ks if not done(k)]; from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:   # (the next slab is prepared while one is solved)
        nx = ex.submit(prep, ks[0]) if ks else None
        for i, k in enumerate(ks):
            tp = nx.result() if nx else prep(k); stop = os.path.exists(f"{W}/stop"); nx = ex.submit(prep, ks[i + 1]) if i + 1 < len(ks) and not stop and not late() else None; slab(k, tp)
            if stop: print("stopped", flush=True); break
elif E["MODE"] == "sweep":
    import json, resource
    A, B = BL; assert A % 2 == 0 and B % 2 == 0; BD = f"{W}/b{A:03d}_{B:03d}"; os.makedirs(BD, exist_ok=True); n_ = (B - A) * P + N; za0 = z0(A); st = json.load(open(BD + "/state.json")) if os.path.exists(BD + "/state.json") else None
    sl = lambda k: np.load(f"{d(k)}/S.npy", mmap_mode="r"); grid = lambda a_, b_: f"z {a_} {b_} {DZ} nt {NT} dr {DR} rmax {RMAX} hand {float(E.get('HAND', '1')):+.0f} cut_deg 0.00\n"
    def put(st): open(BD + "/state.tmp", "w").write(json.dumps(st)); os.replace(BD + "/state.tmp", BD + "/state.json")
    def snap(p): np.save(f"{BD}/tmp.npy", S); os.replace(f"{BD}/tmp.npy", f"{BD}/p{p}.npy")
    if st is None:
        S = np.lib.format.open_memmap(BD + "/S.npy", "w+", np.float32, (n_, NT, NR))
        for k in range(A, B + 1, 2): S[(k - A) * P:(k - A) * P + N] = sl(k)
        for k in range(A + 1, B, 2): S[(k - A) * P + 2:(k - A) * P + 14] = sl(k)[2:14]
        S.flush(); open(BD + "/grid.txt", "w").write(grid(za0, za0 + (n_ - 1) * DZ)); snap(0); st = {"pass": 1, "win": 0}; put(st)
    S = np.lib.format.open_memmap(BD + "/S.npy", "r+"); PF = BD + "/ph.i16"; nh = (n_ - 1) * DZ // 2 + 1; pl = PH * PW * 2
    if not os.path.exists(PF) or os.path.getsize(PF) != nh * pl: subprocess.run(["nice", "-n", "19", "bash", "-c", f"zstd -dcq '{PZ}' | tail -c +{za0 // 2 * pl + 1} | head -c {nh * pl} > '{PF}.part'"], check=True); assert os.path.getsize(PF + ".part") == nh * pl; os.replace(PF + ".part", PF)
    ph = np.memmap(PF, np.int16, "r", shape=(nh, PH, PW)); dirs = {}
    def dir_(i):   # the CT's directions at node i of the block, from the slab that has it furthest from its end
        k = min(max((i - 2) // P, 0), B - A); return k, i - k * P
    while st["pass"] <= int(E.get("SWEEPS", "3")):
        p = st["pass"]; W_ = list(range(P // 2, n_ - N + 1, P)) if p % 2 else list(range(0, n_ - N + 1, 2 * P)) + list(range(P, n_ - N + 1, 2 * P))
        for w in range(st["win"], len(W_)):
            if os.path.exists(f"{W}/stop"): print("stopped", flush=True); sys.exit()
            i = W_[w]; a_, b_ = za0 + i * DZ, za0 + (i + N - 1) * DZ; T = BD + "/cur"; os.makedirs(T, exist_ok=True); t = time.time(); old = np.array(S[i:i + N]); np.save(T + "/S.npy", old); open(T + "/grid.txt", "w").write(grid(a_, b_)); np.save(T + "/ph.npy", ph[i * DZ // 2:(i + N - 1) * DZ // 2 + 1])
            at = [dir_(i + q) for q in range(N)]; z_ = {k: np.load(f"{d(A + k)}/dirs.npz") for k in {k for k, _ in at}}; nd = {}
            for nm in ("dt", "dz", "c"): v = {k: z_[k][nm] for k in z_}; nd[nm] = np.stack([v[k][q] for k, q in at])
            np.savez(T + "/n.npz", **nd); del nd, v; pin = ([f"{T}:{a_},{a_ + DZ}"] if i else []) + ([f"{T}:{b_ - DZ},{b_}"] if i + N < n_ else [])
            D0 = d; run_log = f"{BD}/sweep"; open(run_log + ".log", "a").close(); d = lambda k: run_log if k == "sweep" else D0(k)
            run("sweep", "phisolve.py", T + "/ph.npy", a_ // 2, UMB, "-", "-", a_, 0, 0, T + "/o", a_, b_, NORM=T + "/n.npz", NOPH=1, TRAIN="s", RMAX=RMAX, DZ=DZ, NT=NT, DR=DR, INIT=T, WARM=1, NIT=2, RTOL="2e-5", PIN=" ".join(pin), VOID="")
            d = D0; o = np.load(T + "/o/S.npy"); c_ = np.abs(o - old); S[i:i + N] = o; S.flush(); st["win"] = w + 1; put(st)
            print(f"{time.strftime('%H:%M')} pass {p} window {w + 1}/{len(W_)} z {a_}..{b_}: {time.time() - t:.0f} s, |change| p50 {np.median(c_):.3f} p95 {np.percentile(c_, 95):.3f}, peak of a solve so far {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6:.1f} GB", flush=True)
        snap(p); st = {"pass": p + 1, "win": 0}; put(st)
    print("sweeps done", flush=True)
else:
    S = np.lib.format.open_memmap(f"{W}/S.npy", "w+", np.float32, (nz, NT, NR)); S[:] = np.nan; J = []
    for k in list(range(0, K, 2)) + list(range(1, K, 2)):
        if not done(k): print("missing", k); continue
        s = np.load(f"{d(k)}/S.npy", mmap_mode="r"); i0 = k * P
        if k % 2 == 0: a_, b_ = 0 if k == 0 else 2, len(s) if k == K - 1 else len(s) - 2; S[i0 + a_:i0 + b_] = s[a_:b_]
        else:   # its pinned nodes: how far from the neighbours' it ended
            J.append((k, *[np.percentile(abs(np.asarray(s[q]) - np.asarray(S[i0 + q])), [50, 99]).round(3) for q in (1, 14)])); S[i0 + 2:i0 + 14] = s[2:14]
    S.flush(); open(f"{W}/grid.txt", "w").write((lambda k: open(f"{d(k)}/grid.txt").read().replace(f"{z0(k)} {z1(k)} ", f"{ZA} {ZB} ", 1))(next(k for k in range(K) if done(k)))); print("joints (slab, |step| p50 p99 below, above):", *J, sep="\n")
