"""sr4shards.py INDEX OUT: sr4pairs as tar shards for HF (vast jobs): s00 = 100 train + 60 held pairs (the timing smoke and a
quick G2 eval), s01.. the rest, ~250 pairs each; OUT/index.tsv with dirs relative (pairs/<kind>/<name>), untar under one root."""
import os, random, sys, tarfile
idx, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rows = [l.rstrip("\n").split("\t") for l in open(idx) if not l.startswith("#") and l.strip()]
rng = random.Random(1)
tr = [r for r in rows if r[1] == "train"]; he = [r for r in rows if r[1] == "held"]
rng.shuffle(tr); rng.shuffle(he)
shards = [tr[:100] + he[:60]]
rest = he[60:] + tr[100:]
shards += [rest[i:i + 250] for i in range(0, len(rest), 250)]
with open(os.path.join(out, "index.tsv"), "w") as f:
    f.write("#name\tsplit\tkind\tscroll\tscan\tlr_um\thr_um\tdir\tshard\n")
    for k, s in enumerate(shards):
        for r in s: f.write("\t".join(r[:7] + [f"pairs/{r[2]}/{r[0]}", f"s{k:02d}"]) + "\n")
for k, s in enumerate(shards):
    p = os.path.join(out, f"s{k:02d}.tar")
    if os.path.exists(p): continue
    with tarfile.open(p + ".part", "w") as t:
        for r in s: t.add(r[7], arcname=f"pairs/{r[2]}/{r[0]}")
    os.replace(p + ".part", p)
    print(f"s{k:02d}: {len(s)} pairs, {os.path.getsize(p) / 1e9:.2f} GB", flush=True)
