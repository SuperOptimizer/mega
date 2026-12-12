"""fragfetchir.py VOLPKG_URL SURFDIR ZARR LEVEL DST: a fragment with IR for the dense-IR ink targets (Frag1-4: training; 5-6 stay
validation only): the surface map and its images (SURFDIR/{result.ppm, ir.png, inklabels.png, mask.png}) and, of the CT zarr's
pyramid level LEVEL (6th argument: other names for those four files), only the chunks within 2 chunks of the surface (the fragment is a thin sheet), into DST/{...,volsrc.zarr}.
DST/fetch.json records the level and its voxel size factor (2^LEVEL of the surface map's voxels).
  e.g. fragfetchir.py https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg working/54keV_exposed_surface \\
                      volumes_zarr/54keV_3.24um_.zarr 1 /data/mega/frag/frag1"""
import json, os, subprocess, sys
import numpy as np
U, SD, Z, L, D = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
# optional 6th argument: other file names in SURFDIR, e.g. Frag4's "result.ppm=extras/X.ppm,ir.png=extras/X_ir.png,inklabels.png=X_inklabels.png,mask.png=X_mask.png"
NAMES = dict(kv.split("=", 1) for kv in sys.argv[6].split(",")) if len(sys.argv) > 6 else {}
os.makedirs(D + "/volsrc.zarr", exist_ok=True)
def get(u, p):
    if not os.path.exists(p) or os.path.getsize(p) == 0: subprocess.run(["curl", "-sfL", "--retry", "3", "-o", p, u], check=True)
for x in ["result.ppm", "ir.png", "inklabels.png", "mask.png"]:
    get(f"{U}/{SD}/{NAMES.get(x, x)}", f"{D}/{x}")
get(f"{U}/{Z}/{L}/.zarray", f"{D}/volsrc.zarr/.zarray")
za = json.load(open(f"{D}/volsrc.zarr/.zarray")); ch = np.array(za["chunks"]); shp = np.array(za["shape"])
# surface points (every 16th pixel) -> level-L voxels (z y x) -> chunk keys within 2 chunks
with open(D + "/result.ppm", "rb") as f:
    hdr = {}
    while True:
        ln = f.readline().decode().strip()
        if ln == "<>": break
        k, v = ln.split(":", 1); hdr[k.strip()] = v.strip()
    W, H, dim = int(hdr["width"]), int(hdr["height"]), int(hdr["dim"])
    ppm = np.memmap(f, np.float64, "r", offset=f.tell(), shape=(H, W, dim))
    p = np.asarray(ppm[::16, ::16, :3]).reshape(-1, 3)
p = p[np.any(p != 0, 1)]
zyx = p[:, ::-1] / 2 ** L
c = np.unique(np.floor(zyx / ch).astype(int), axis=0)
keys = set()
for d in np.array(np.meshgrid([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2], indexing="ij")).reshape(3, -1).T:
    for k in c + d:
        if np.all(k >= 0) and np.all(k * ch < shp): keys.add(tuple(int(v) for v in k))
todo = [k for k in sorted(keys) if not os.path.exists(f"{D}/volsrc.zarr/{k[0]}/{k[1]}/{k[2]}")]
print(f"{len(p)} surface samples, {len(keys)} chunks near the surface, {len(todo)} to fetch", flush=True)
for k in todo: os.makedirs(f"{D}/volsrc.zarr/{k[0]}/{k[1]}", exist_ok=True)
xa = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sfL --retry 3 -o "{D}/volsrc.zarr/{{}}.part" "{U}/{Z}/{L}/{{}}" && '
                       f'mv "{D}/volsrc.zarr/{{}}.part" "{D}/volsrc.zarr/{{}}" || rm -f "{D}/volsrc.zarr/{{}}.part"'], stdin=subprocess.PIPE, text=True)
xa.communicate("\n".join(f"{a}/{b}/{c_}" for a, b, c_ in todo))
json.dump({"volpkg": U, "surface": SD, "zarr": Z, "level": L, "scale": 2 ** L, "chunks": len(keys)}, open(D + "/fetch.json", "w"), indent=1)
print("done", subprocess.run(["du", "-sh", D], capture_output=True, text=True).stdout.strip())
