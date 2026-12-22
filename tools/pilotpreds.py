"""pilotpreds.py STAGE TEACHDIR OUT ITEMS3D [EXTRA=DIR ...]: ink3d.py preds from a teach/pilot stage: each model's splat prob (0 where its
weight is 0) and teach3d's teacher as OUT/<name>/{ink.u8.zst, infer.json (origin 0, the box shape, scale 3.90083: 2.4 um voxels per
9.362 um item voxel)}, linked as pred-<name> into every item dir of ITEMS3D (pilotitems.py's); EXTRA=DIR links an existing pred dir
(e.g. dg78k=$MEGA_DATA/p4train/b0/pred-dg78k, the upstream 3D model on the same box at 9.362 um). Prints the --pred list."""
import json, os, subprocess, sys
import numpy as np, zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec  # noqa: F401
stage, teach, out, items = sys.argv[1:5]; extra = sys.argv[5:]
os.makedirs(out, exist_ok=True)
names = []
def put(name, vol):
    d = f"{out}/{name}"; os.makedirs(d, exist_ok=True)
    if not os.path.exists(f"{d}/ink.u8.zst"):
        p = subprocess.Popen(["zstd", "-q", "-3", "-T8", "-o", f"{d}/ink.u8.zst"], stdin=subprocess.PIPE)
        for z0 in range(0, vol.shape[0], 128): p.stdin.write(np.ascontiguousarray(vol(z0)).tobytes())
        p.stdin.close(); p.wait()
    json.dump({"origin": [0, 0, 0], "shape": list(vol.shape), "scale": 3.90083}, open(f"{d}/infer.json", "w"))
    names.append(name); print(f"pilotpreds: {name}", file=sys.stderr, flush=True)
class V:
    def __init__(s, f, shape): s.f, s.shape = f, shape
    def __call__(s, z0): return s.f(z0)
for m in sorted(f[:-len("-prob.zarr")] for f in os.listdir(stage) if f.endswith("-prob.zarr")):
    P = zarr.open(f"{stage}/{m}-prob.zarr", mode="r"); W = zarr.open(f"{stage}/{m}-weight.zarr", mode="r")
    put(m, V(lambda z0, P=P, W=W: np.where(np.asarray(W[z0:z0 + 128]) > 0, np.asarray(P[z0:z0 + 128]), 0).astype(np.uint8), P.shape))
T = zarr.open(f"{teach}/teacher-prob.zarr", mode="r")
put(os.environ.get("TNAME", "teacher"), V(lambda z0: np.asarray(T[z0:z0 + 128]), T.shape))
links = {n: f"{out}/{n}" for n in names}
for e in extra: k, v = e.split("=", 1); links[k] = v; names.append(k)
for it in os.listdir(items):
    for n, d in links.items():
        l = f"{items}/{it}/pred-{n}"
        if not os.path.lexists(l): os.symlink(d, l)
print(",".join(names))
