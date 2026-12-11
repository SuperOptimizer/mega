"""sslbatches.py OUT N REGIONDIR... [--b B] [--seed S]: N fixed real-data batches for megadv's ssl step (add1b's layout), cut from
`mega pair` regions (ESRF 9.362 um crops of non-reserved scrolls with registered 2.4 um sub-windows): the stopgap feed for a7da's
500-step precision accept runs until mega's M2 loader exists. Every box read is in OUT/boxes.txt (build/reserved format).

Per batch file OUT/bNNNNN.bin.zst (zstd of the raw arrays below, in this order, C order, little-endian):
  globals  u8  [B][2][192^3]   two global crops of the same region, the second an augmented view (flip / transpose / gamma)
  stats    f32 [B][2][4]       each global's p1, p99, median, MAD (of its u8 values)
  locals   u8  [B][4][96^3]    local crops inside the first global's box
  masks    u8  [B][2][24^3]    iBOT block masks over the 8^3-voxel patch tokens, 30-50% masked
  xres     f32 [B]             1 where global 2 is the 2.4 um resample (always 0 here: the regions hold 2.4 um only on sub-windows)
  upoff    i32 [B][3]          the 64^3 up-res window's offset (z y x) in global 1
  uptgt    u8  [B][256^3]      the registered 2.4 um CT on the x4 grid over that window (ct2 of a sub-window)
  upw      f32 [B]             1 where uptgt is real, 0 when no sub-window fits in global 1 (then uptgt is zeros)
OUT/layout.json lists the arrays, shapes and byte offsets."""
import json, os, subprocess, sys
import numpy as np

def rd(p): return np.frombuffer(subprocess.run(["zstd", "-dqc", p], capture_output=True, check=True).stdout, np.uint8)
def wz(p, b): subprocess.run(["zstd", "-q", "-6", "-T4", "-f", "-o", p], input=b, check=True)

out, N = sys.argv[1], int(sys.argv[2])
dirs = [a for a in sys.argv[3:] if not a.startswith("--") and os.path.isdir(a)]
B, seed = 1, 0
for i, a in enumerate(sys.argv):
    if a == "--b": B = int(sys.argv[i + 1])
    if a == "--seed": seed = int(sys.argv[i + 1])
G, L, T, FS, F = 192, 96, 8, 64, 4
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(seed)
regs = []
for d in dirs:
    j = json.load(open(d + "/pair.json")); R = j["R"]
    regs.append((d, j, rd(d + "/ct9.u8.zst").reshape(R, R, R)))
box = open(out + "/boxes.txt", "w")

def stats(v):
    v = v.astype(np.float32); p1, p99, med = np.percentile(v, [1, 99, 50]); return [p1, p99, med, float(np.median(np.abs(v - med)))]
def aug(v):
    for ax in range(3):
        if rng.random() < 0.5: v = np.flip(v, ax)
    v = np.transpose(v, rng.permutation(3))
    g = np.exp(rng.uniform(-0.3, 0.3))
    return np.clip(255 * (v / 255.0) ** g + 0.5, 0, 255).astype(np.uint8)
def blockmask():
    n = G // T; m = np.zeros((n, n, n), np.uint8); target = rng.uniform(0.3, 0.5) * n ** 3
    while m.sum() < target:
        s = rng.integers(2, 7, 3); o = [rng.integers(0, n - k + 1) for k in s]
        m[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]] = 1
    return m

lay = None
for bi in range(N):
    arr = {k: [] for k in ["globals", "stats", "locals", "masks", "xres", "upoff", "uptgt", "upw"]}
    for _ in range(B):
        d, j, ct = regs[rng.integers(len(regs))]
        R = ct.shape[0]
        # global 1 placed so that a sub-window lies inside it when possible
        subs = j["subs_zyx"]; k = rng.integers(len(subs)) if subs else None
        if k is not None:
            s0 = np.array(subs[k]); lo = np.maximum(s0 + FS - G, 0); hi = np.minimum(s0, R - G)
            o = np.array([rng.integers(a, b + 1) if b >= a else min(max(s0[t], 0), R - G) for t, (a, b) in enumerate(zip(lo, hi))])
        else:
            o = rng.integers(0, R - G + 1, 3)
        g1 = ct[o[0]:o[0] + G, o[1]:o[1] + G, o[2]:o[2] + G]
        o2 = np.clip(o + rng.integers(-32, 33, 3), 0, R - G)
        g2 = aug(ct[o2[0]:o2[0] + G, o2[1]:o2[1] + G, o2[2]:o2[2] + G])
        arr["globals"] += [g1, g2]; arr["stats"] += [stats(g1), stats(g2)]
        for _l in range(4):
            lo_ = rng.integers(0, G - L + 1, 3); arr["locals"].append(aug(g1[lo_[0]:lo_[0] + L, lo_[1]:lo_[1] + L, lo_[2]:lo_[2] + L]))
        arr["masks"] += [blockmask(), blockmask()]; arr["xres"].append(0.0)
        if k is not None and np.all(np.array(subs[k]) - o >= 0) and np.all(np.array(subs[k]) - o + FS <= G):
            arr["upoff"].append(np.array(subs[k]) - o); arr["upw"].append(1.0)
            arr["uptgt"].append(rd(f"{d}/sub{k:02d}_ct2.u8.zst").reshape(FS * F, FS * F, FS * F))
        else:
            arr["upoff"].append(np.zeros(3, int)); arr["upw"].append(0.0); arr["uptgt"].append(np.zeros((FS * F,) * 3, np.uint8))
        bo = j["boxes"] if "boxes" in j else None
        fo = np.array(j["centre_zyx"]) - R // 2
        for oo in (o, o2):
            a = fo + oo; box.write(f"{j['scroll']} {j['fixed']} {a[0]} {a[1]} {a[2]} {a[0] + G} {a[1] + G} {a[2] + G}\n")
    parts = [("globals", np.stack(arr["globals"]).reshape(B, 2, G, G, G).astype(np.uint8)),
             ("stats", np.array(arr["stats"], np.float32).reshape(B, 2, 4)),
             ("locals", np.stack(arr["locals"]).reshape(B, 4, L, L, L).astype(np.uint8)),
             ("masks", np.stack(arr["masks"]).reshape(B, 2, (G // T) ** 3).astype(np.uint8)),
             ("xres", np.array(arr["xres"], np.float32)), ("upoff", np.array(arr["upoff"], np.int32).reshape(B, 3)),
             ("uptgt", np.stack(arr["uptgt"]).reshape(B, (FS * F) ** 3).astype(np.uint8)), ("upw", np.array(arr["upw"], np.float32))]
    if lay is None:
        off = 0; lay = []
        for n, a in parts: lay.append({"name": n, "dtype": str(a.dtype), "shape": list(a.shape), "offset": off}); off += a.nbytes
        json.dump({"B": B, "batches": N, "arrays": lay, "bytes": off, "regions": dirs, "seed": seed}, open(out + "/layout.json", "w"), indent=1)
    wz(f"{out}/b{bi:05d}.bin.zst", b"".join(np.ascontiguousarray(a).tobytes() for _, a in parts))
    if bi % 50 == 0: print(f"batch {bi}/{N}", flush=True)
box.close()
print(f"{N} batches of B {B} in {out}")
