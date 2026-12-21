"""slabs.py WORK CT_LEVEL_DIR UMB PHASE.i16.zst PD PH PW [ZA ZB]: phisolve over a whole scroll, slab by slab, in one S. Slabs of N z nodes start every P nodes
(N 16, P 12). The even ones are solved alone; each odd one is then solved held (phisolve PIN) to its two finished neighbours at the nodes 2 and 3 in from their
edges, so S has no step in z and what two neighbours disagree about is spread over the slab between them. Resumable: a slab with S.npy is done; one solve at a time.
A step waits while under MINMEM (40) GB are free. After LATE (epoch seconds): cores CORES2, 8 threads, and the next slab is prepared only once the last is solved.
Env: DZ (8), NT (1024), DR (3), RMAX (1560), CORES (taskset list), ROWS=1: CT ridge rows (ridgesheets, ridgegroup, denserows), VOID=1: ctvoids; the rest (WN, KT, ...) reaches phisolve.
MODE join: WORK/S.f32 [nodes][NT][NR] from the finished slabs (even slabs' own nodes, the odd ones between them) and WORK/grid.txt; reports the steps at the joints."""
import sys, os, subprocess, time, numpy as np
a = sys.argv; W, CT, UMB, PZ = a[1:5]; PD, PH, PW = map(int, a[5:8]); ZA = int(a[8]) if len(a) > 8 else 872; ZB = int(a[9]) if len(a) > 9 else 8104; E = os.environ; H = os.path.dirname(os.path.abspath(__file__))
DZ, NT, DR, RMAX, N, P = int(E.get("DZ", "8")), int(E.get("NT", "1024")), float(E.get("DR", "3")), float(E.get("RMAX", "1560")), int(E.get("N", "16")), int(E.get("P", "12")); NR = int(RMAX / DR) + 1
os.makedirs(W, exist_ok=True); late = lambda: time.time() > float(E.get("LATE", "inf"))
nz = (ZB - ZA) // DZ + 1; K = max(1, (nz - N + P - 1) // P + 1); K += 1 - K % 2; nz = (K - 1) * P + N; ZB = ZA + (nz - 1) * DZ   # (an odd count, the last one an even slab: the end moves up)
assert ZB // 2 < PD, 'the slabs run past the phase'
z0 = lambda k: ZA + k * P * DZ; z1 = lambda k: min(z0(k) + (N - 1) * DZ, ZB); d = lambda k: f"{W}/s{k:03d}"; done = lambda k: os.path.exists(f"{d(k)}/S.npy")
def run(k, *c, **e):
    n = 8 if late() else int(E.get("NCORE", "8")); C = ["taskset", "-c", E.get("CORES2" if late() else "CORES", "24-31"), "nice", "-n", "19", sys.executable]; e = {"NP": n, "NTH": n, "MKL_NUM_THREADS": n, "OMP_NUM_THREADS": n if c[0] == "phisolve.py" else 1, **e}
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
    for f in ("ph.npy", "n.npz", "v.npz", "rows.npz", "rs/sheets.npz", "rs/rows.npz", "rg/sheets.npz", "o/conflict_rows.npy", "prep.ok"):
        if os.path.exists(T + f): os.remove(T + f)
    os.replace(T + "o/S.npy", T + "S.npy"); print(f"{time.strftime('%H:%M')} slab {k} of {K}, z {a_}..{b_}: prepared in {tp:.0f} s, solved in {time.time() - t:.0f} s; " + "; ".join(l.strip() for l in open(T + "report.txt") if "phi: det" in l), flush=True)
if E.get("MODE") != "join":
    ks = [int(x) for x in E["ONLY"].split()] if E.get("ONLY") else [k for k in range(0, K, 2)] + [k for k in range(1, K, 2)]
    ks = [k for k in ks if not done(k)]; from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:   # (the next slab is prepared while one is solved)
        nx = ex.submit(prep, ks[0]) if ks else None
        for i, k in enumerate(ks):
            tp = nx.result() if nx else prep(k); stop = os.path.exists(f"{W}/stop"); nx = ex.submit(prep, ks[i + 1]) if i + 1 < len(ks) and not stop and not late() else None; slab(k, tp)
            if stop: print("stopped", flush=True); break
else:
    S = np.lib.format.open_memmap(f"{W}/S.npy", "w+", np.float32, (nz, NT, NR)); S[:] = np.nan; J = []
    for k in list(range(0, K, 2)) + list(range(1, K, 2)):
        if not done(k): print("missing", k); continue
        s = np.load(f"{d(k)}/S.npy", mmap_mode="r"); i0 = k * P
        if k % 2 == 0: a_, b_ = 0 if k == 0 else 2, len(s) if k == K - 1 else len(s) - 2; S[i0 + a_:i0 + b_] = s[a_:b_]
        else:   # its pinned nodes: how far from the neighbours' it ended
            J.append((k, *[np.percentile(abs(np.asarray(s[q]) - np.asarray(S[i0 + q])), [50, 99]).round(3) for q in (1, 14)])); S[i0 + 2:i0 + 14] = s[2:14]
    S.flush(); open(f"{W}/grid.txt", "w").write((lambda k: open(f"{d(k)}/grid.txt").read().replace(f"{z0(k)} {z1(k)} ", f"{ZA} {ZB} ", 1))(next(k for k in range(K) if done(k)))); print("joints (slab, |step| p50 p99 below, above):", *J, sep="\n")
