"""ink9prep.py CASE OUT [--fixed SCAN] [--max-points N]: one official ink_9um validation-mask segment (scrollprize, MIT: the HF bucket
scrollprize/datasets ink_9um/labels/aligned-scrollprizeorg-21slices/CASE: pherc0139-w016, pherc0814-46527, pherc1667-w029) as an
item of mega's harness on a REAL ~9 um scan of the same scroll (the prize's setting), in tools/fragprep.py's format.

The labels (CASE_inklabels.zarr, CASE_validation_mask.zarr: [21][H][W] u8 on the level-2 canvas of the segment's surface volume on a
2.4 um scan; channel 10 is the surface) are read only inside the validation mask. Their .zattrs give that surface volume: its
segment and the 2.4 um scan (MOVING). The segment's mesh on MOVING (open-data .../segments/SEG/mesh/<id>-on-MOVING-<um>um.tifxyz,
stored every 20 level-0 canvas px = every 5 label px, upsampled bilinearly as tools/p4prep.py does) gives each label pixel's
position and normal on MOVING; the refined scan transform MOVING_to_FIXED (/data/mega/transforms/SCROLL/transforms: affine plus a
residual field, p50 ~1 um; fixed -> moving m = A^-1 (p + D(p)) as src/pair.c, inverted here by fixed-point iteration
p = A m - D(p)) carries them to the 9.362 um scan FIXED. That scan's chunks around the points are fetched into OUT/src/ct.zarr; OUT/
vol9.zarr (the crop, u8), surf.npz (pos in vol9 voxels, nrm, ink = channel 10 > 0 (the labels are 0 / 1), ij = label px), prep.json. Score with
tools/fragscore.py / surfprofile.py / val.sh as the other items. Validation only: never trained on."""
import json, os, re, subprocess, sys, urllib.parse, urllib.request
import numpy as np, tifffile, zarr
from numcodecs import Blosc

CASE, OUT = sys.argv[1], sys.argv[2]
a = sys.argv
FIXED = a[a.index("--fixed") + 1] if "--fixed" in a else None
MAXP = int(a[a.index("--max-points") + 1]) if "--max-points" in a else 3_000_000
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
BK = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/labels/aligned-scrollprizeorg-21slices/" + CASE
BKAPI = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices/" + CASE
TR = "/data/mega/transforms"
os.makedirs(OUT + "/src", exist_ok=True)

def get(url, dst=None):
    for i in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120).read()
            if dst: open(dst, "wb").write(b)
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            import time; time.sleep(min(2 ** i, 60))
    raise RuntimeError(url)

def bucket_zarr(name):
    """CASE/name (a zarr v2, level "0") mirrored into OUT/src/name: the metadata, then every chunk (parallel curl; the bucket's
    empty chunks are tiny)"""
    d = f"{OUT}/src/{name}"
    for k in [".zattrs", ".zgroup", "0/.zarray"]:
        os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True)
        if not os.path.exists(f"{d}/{k}"): get(f"{BK}/{name}/{k}", f"{d}/{k}")
    za = json.load(open(f"{d}/0/.zarray")); sh, ch = za["shape"], za["chunks"]
    keys = [f"0/0.{i}.{j}" for i in range((sh[1] + ch[1] - 1) // ch[1]) for j in range((sh[2] + ch[2] - 1) // ch[2])]
    todo = [k for k in keys if not os.path.exists(f"{d}/{k}")]
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c",
                          f'curl -sfL -A curl/8 --retry 5 --retry-all-errors -o "{d}/{{}}.part" "{BK}/{name}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))
    return d

# 1. labels and validation mask (channel 10), and where they came from
dm = bucket_zarr(f"{CASE}_validation_mask.zarr")
dl = bucket_zarr(f"{CASE}_inklabels.zarr")
att = json.load(open(f"{dl}/.zattrs"))
sv = att["source_surface_volume"]   # .../SCROLL/segments/SEG/surface-volumes/<um>um-...-volume-MOVING.zarr
m = re.match(r".*amazonaws\.com/([^/]+)/segments/([^/]+)/surface-volumes/([0-9.]+)um-.*-volume-(\d+)\.zarr", sv)
SCROLL, SEG, MUM, MOVING = m.group(1), m.group(2), m.group(3), m.group(4)
assert att.get("source_surface_volume_level") == 2 and att.get("annotation_center_channel", 10) == 10, att
vm = zarr.open(dm, mode="r")["0"][10] > 0
ys, xs = np.nonzero(vm); r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
lab = zarr.open(dl, mode="r")["0"][10, r0:r1, c0:c1]; vm = vm[r0:r1, c0:c1]
print(f"{CASE}: {SCROLL} segment {SEG} on {MOVING} ({MUM} um); validation mask {int(vm.sum())} px in rows {r0}:{r1} cols {c0}:{c1}, "
      f"ink {float((lab[vm] > 0).mean()):.4f}", flush=True)

# 2. the mesh on MOVING at the label pixels (mesh node i <-> label px 5 i, as p4prep.py)
sid = SEG.split("-")[0].split("_")[0]
mdir = f"{OUT}/src/mesh"; os.makedirs(mdir, exist_ok=True)
lst = get(f"{S3}/?list-type=2&prefix={SCROLL}/segments/{SEG}/mesh/&delimiter=/").decode()
cands = [p for p in re.findall(r"<Prefix>([^<]*)</Prefix>", lst) if f"-on-{MOVING}-" in p and "-t2" not in p]
assert cands, f"no mesh on {MOVING}"
for c in "xyz":
    if not os.path.exists(f"{mdir}/{c}.tif"): get(f"{S3}/{cands[0]}{c}.tif", f"{mdir}/{c}.tif")
X, Y, Zm = (tifffile.imread(f"{mdir}/{c}.tif").astype(np.float64) for c in "xyz")
ok0 = (Zm > 0) & np.isfinite(Zm)
g0, g1 = r0 // 5, min((r1 - 1) // 5 + 2, Zm.shape[0]); h0, h1 = c0 // 5, min((c1 - 1) // 5 + 2, Zm.shape[1])
def lerp(A, rr, cc):
    y0 = np.clip(np.floor(rr).astype(int), 0, A.shape[0] - 2); x0 = np.clip(np.floor(cc).astype(int), 0, A.shape[1] - 2)
    fy, fx = rr - y0, cc - x0
    return A[y0, x0] * (1 - fy) * (1 - fx) + A[y0 + 1, x0] * fy * (1 - fx) + A[y0, x0 + 1] * (1 - fy) * fx + A[y0 + 1, x0 + 1] * fy * fx
rr, cc = np.meshgrid((np.arange(r0, r1)) / 5.0, (np.arange(c0, c1)) / 5.0, indexing="ij")
okm = lerp(ok0.astype(np.float64), rr, cc) > 0.999
P = np.stack([lerp(A, rr, cc) for A in (X, Y, Zm)], -1)   # x y z on MOVING, level 0
du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0); Nn = np.cross(du, dv); Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
sel = vm & okm
ij = np.argwhere(sel); Pm, Nm, I = P[sel], Nn[sel], lab[sel] > 0   # (labels 0 / 1; > 0 also takes 0 / 255)
if len(Pm) > MAXP:
    k = np.sort(np.random.default_rng(0).choice(len(Pm), MAXP, replace=False)); ij, Pm, Nm, I = ij[k], Pm[k], Nm[k], I[k]
print(f"mesh {cands[0].rstrip('/').split('/')[-1]}: {len(Pm)} labelled points on the surface, ink {I.mean():.4f}", flush=True)

# 3. MOVING -> FIXED by the refined transform (inverse of src/pair.c's f2m); a scroll with no ~9 um scan (PHerc1667: only 2.4 and
# 1.1 um) keeps MOVING and degrades it to 9.362 um with M1 below (as tools/p4prep.py does for Paris 4)
tds = [t for t in os.listdir(f"{TR}/{SCROLL}/transforms") if t.startswith(MOVING + "_to_") and (FIXED is None or t.endswith("_" + FIXED))] \
    if os.path.isdir(f"{TR}/{SCROLL}/transforms") else []
DEG = not tds
if DEG:
    FIXED, TD, err = MOVING, None, np.zeros(1)
    Pf, Nf = Pm.copy(), Nm.copy()
    print(f"no transform from {MOVING}: its own scan, degraded to 9.362 um by M1", flush=True)
else:
    TD = f"{TR}/{SCROLL}/transforms/{tds[0]}"; FIXED = tds[0].split("_to_")[1]
    A = np.array(json.load(open(TD + "/transform.json"))["transformation_matrix"], np.float64).reshape(-1, 4)[:3]
    fj = json.load(open(TD + "/field.json")); nz, ny, nx = fj["shape"][:3]; org = np.array(fj["origin_xyz"]); sp = fj["spacing"]
    Dfield = np.fromfile(TD + "/field.f32", np.float32).reshape(nz, ny, nx, 3)
    from scipy.ndimage import map_coordinates
    def Dat(p):   # the field at fixed (x, y, z), trilinear, clamped
        g = (p - org) / sp; g = np.clip(g, 0, np.array([nx, ny, nz]) - 1)
        return np.stack([map_coordinates(Dfield[..., k], [g[:, 2], g[:, 1], g[:, 0]], order=1, mode="nearest") for k in range(3)], -1)
    Am = Pm @ A[:, :3].T + A[:, 3]; Pf = Am.copy()
    for _ in range(20): Pf = Am - Dat(Pf)
    Nf = Nm @ A[:, :3].T; Nf /= np.maximum(np.linalg.norm(Nf, axis=-1, keepdims=True), 1e-9)
    Ai = np.linalg.inv(np.vstack([A, [0, 0, 0, 1]]))[:3]
    back = (Pf + Dat(Pf)) @ Ai[:, :3].T + Ai[:, 3]
    err = np.linalg.norm(back - Pm, axis=1)
    print(f"transform {tds[0]}: inverse round trip p50 {np.median(err):.3f} p99 {np.percentile(err, 99):.3f} moving voxels", flush=True)

# 4. the FIXED scan's crop around the points (S3 chunks), as vol9
src = [l.split("\t") for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/sslsources.tsv")) if not l.startswith("#")]
url = [s_[6] for s_ in src if len(s_) > 6 and s_[1] == SCROLL and s_[2] == FIXED]
assert url, f"{SCROLL} {FIXED} not in data/sslsources.tsv"
URL = url[0] + "/0"
zyx = Pf[:, ::-1]; lo = np.floor(zyx.min(0)).astype(int) - 24; hi = np.ceil(zyx.max(0)).astype(int) + 25
za = json.loads(get(URL + "/.zarray")); shp = np.array(za["shape"]); lo = np.maximum(lo, 0); hi = np.minimum(hi, shp); ch = np.array(za["chunks"])
d = OUT + "/src/ct.zarr"; os.makedirs(d, exist_ok=True); open(d + "/.zarray", "w").write(json.dumps(za))
c = np.unique(np.floor(zyx / ch).astype(int), axis=0); keys = set()
for dd in np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T:
    for k in c + dd:
        if np.all(k >= 0) and np.all(k * ch < shp): keys.add(tuple(int(t) for t in k))
todo = [k for k in sorted(keys) if not os.path.exists(f"{d}/{k[0]}/{k[1]}/{k[2]}")]
for k in todo: os.makedirs(f"{d}/{k[0]}/{k[1]}", exist_ok=True)
print(f"{FIXED}: crop {lo.tolist()}..{hi.tolist()}, {len(keys)} chunks near the surface, {len(todo)} to fetch", flush=True)
p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{URL}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                     stdin=subprocess.PIPE, text=True)
p.communicate("\n".join(f"{a_}/{b_}/{c_}" for a_, b_, c_ in todo))
v = zarr.open(d, mode="r")
if DEG:   # M1 on the 2.4 um crop (data/degmodel-v1.json), positions onto its 9.362 um grid as tools/p4prep.py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import degrade
    model = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/degmodel-v1.json")))
    v9 = degrade.downscale(np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]), float(MUM), model, np.random.default_rng(7))
    sc = 9.362 / float(MUM); shape = np.array(v9.shape)
    zo = zarr.open(OUT + "/vol9.zarr", mode="w", shape=tuple(int(t) for t in shape), chunks=(128, 128, 128), dtype="u1",
                   compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2); zo[:] = v9
    posv = (zyx - lo - (sc - 1) / 2) / sc
else:
    shape = hi - lo
    zo = zarr.open(OUT + "/vol9.zarr", mode="w", shape=tuple(int(t) for t in shape), chunks=(128, 128, 128), dtype="u1",
                   compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
    for z0 in range(0, shape[0], 128):
        z1 = min(z0 + 128, shape[0]); zo[z0:z1] = np.asarray(v[lo[0] + z0:lo[0] + z1, lo[1]:hi[1], lo[2]:hi[2]])
    posv = zyx - lo
np.savez_compressed(OUT + "/surf.npz", pos=posv.astype(np.float32), nrm=Nf[:, ::-1].astype(np.float32), ink=I.astype(np.uint8),
                    ij=ij.astype(np.int32), shape=np.array([r1 - r0, c1 - c0], np.int32))
json.dump({"case": CASE, "scroll": SCROLL, "segment": SEG, "moving": MOVING, "fixed": FIXED, "transform": TD, "degraded_from_um": float(MUM) if DEG else None, "origin_zyx_level0": lo.tolist(),
           "shape": shape.tolist(), "points": int(len(I)), "ink_points": int(I.sum()), "label_rows_cols": [int(r0), int(r1), int(c0), int(c1)],
           "roundtrip_p50_moving_vox": float(np.median(err)), "canvas_um": 4 * float(MUM), "pixel_step": 1}, open(OUT + "/prep.json", "w"), indent=1)
with open(OUT + "/boxes.txt", "w") as f: f.write(f"{SCROLL} {FIXED} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}\n")
print(f"{OUT}: vol9 {shape.tolist()}, {len(I)} points, ink {I.mean():.4f}")
