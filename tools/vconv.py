"""vconv.py SRC.zarr DST.zarr Q [threads]: a zarr v2 u8 array of 128^3 chunks (any codec numcodecs reads) re-encoded as volcomp at Q.
Only the chunks present are converted (missing chunks stay fill). Each chunk is decoded back and compared to its source as it goes:
prints chunks, GB before/after, PSNR over all chunks and the max error; exit 0 only when every chunk converted (and, at Q 0, exactly)."""
import json, os, sys, math, threading, queue
import numpy as np
import numcodecs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec

src, dst, q = sys.argv[1], sys.argv[2], float(sys.argv[3])
nt = int(sys.argv[4]) if len(sys.argv) > 4 else 8
za = json.load(open(os.path.join(src, ".zarray")))
assert za["zarr_format"] == 2 and za["dtype"] in ("|u1", "u1", "<u1") and za["chunks"] == [128, 128, 128] and za.get("order", "C") == "C" and not za.get("filters"), "not a plain u8 128^3 zarr v2"
dec = numcodecs.get_codec(za["compressor"]) if za.get("compressor") else None
enc = vccodec.Volcomp(q)
os.makedirs(dst, exist_ok=True)
zd = dict(za, compressor=enc.get_config())
keys = []
for d, ds, fs in os.walk(src):
    for f in fs:
        if f.startswith(".") or f == "zarr.json": continue
        keys.append(os.path.relpath(os.path.join(d, f), src))
st = {"n": 0, "a": 0, "b": 0, "se": 0.0, "mx": 0, "bad": 0}
lk = threading.Lock()
Q = queue.Queue()
for k in keys: Q.put(k)
def work():
    while True:
        try: k = Q.get_nowait()
        except queue.Empty: return
        try:
            raw = open(os.path.join(src, k), "rb").read()
            a = np.frombuffer(dec.decode(raw) if dec else raw, np.uint8)
            assert a.size == 128 ** 3
            e = enc.encode(a)
            b = np.asarray(enc.decode(e))
            d = a.astype(np.int16) - b.astype(np.int16)
            o = os.path.join(dst, k)
            os.makedirs(os.path.dirname(o), exist_ok=True)
            with open(o + ".tmp", "wb") as f: f.write(e)
            os.replace(o + ".tmp", o)
            with lk:
                st["n"] += 1; st["a"] += len(raw); st["b"] += len(e); st["se"] += float((d.astype(np.int64) ** 2).sum()); st["mx"] = max(st["mx"], int(np.abs(d).max()))
        except Exception as x:
            with lk: st["bad"] += 1
            print("vconv:", k, x, file=sys.stderr)
ts = [threading.Thread(target=work) for _ in range(nt)]
[t.start() for t in ts]; [t.join() for t in ts]
with open(os.path.join(dst, ".zarray"), "w") as f: json.dump(zd, f, indent=1)
for extra in (".zattrs",):
    if os.path.exists(os.path.join(src, extra)): open(os.path.join(dst, extra), "w").write(open(os.path.join(src, extra)).read())
mse = st["se"] / max(st["n"] * 128 ** 3, 1)
psnr = 10 * math.log10(65025 / mse) if mse > 0 else float("inf")
print(f"vconv {src} -> {dst} q {q:g}: {st['n']}/{len(keys)} chunks, {st['a']/1e9:.2f} -> {st['b']/1e9:.2f} GB, PSNR {psnr:.2f} dB, max err {st['mx']}, failed {st['bad']}")
ok = st["bad"] == 0 and st["n"] == len(keys) and (q > 0 or st["mx"] == 0)
print("VCONV OK" if ok else "VCONV FAILED")
sys.exit(0 if ok else 1)
