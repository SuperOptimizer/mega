"""syncref.py TILEDIR OUT.f32: villa's own stage 2 (run_stage2_phase_sync) and the stage-3 blend on `mega wsm` tiles, as the
reference for `uw sync` (same output layout: the half-resolution phase, f32, NaN without CT). Imports villa 78180bea4's
infer_volume.py from $VILLA_SRC with vc_reader stubbed (only the tile loader is replaced: mega wsm's raw tile format).
Default: no umbilicus (a far one, so no edge crosses the branch cut); `auto` as a third argument: villa's estimate, its curve to OUT.umb."""
import sys, types, math, os
import numpy as np
V = os.environ["VILLA_SRC"]   # villa 78180bea4's vesuvius/src (a sparse clone will do)
sys.path[:0] = [V, os.environ["DINOVOL_SRC"]]   # the dir holding dinovol_2: model.py imports it (unused here)
import vesuvius   # the venv's villa (a regular package): the sparse clone (no __init__.py) joins its path
vesuvius.__path__.insert(0, V + "/vesuvius")
vc = types.ModuleType("vc_reader"); vr = types.ModuleType("vc_reader.reader")
for k in ("MemoryCache", "ZarrWriter", "compress_bytes", "create_group", "decompress_bytes", "open_zarr"): setattr(vr, k, None)
vc.tifxyz = None; vc.reader = vr
sys.modules["vc_reader"] = vc; sys.modules["vc_reader.reader"] = vr; sys.modules["vc_reader.tifxyz"] = types.ModuleType("vc_reader.tifxyz")
from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as iv
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import _raised_cosine_taper_3d
from pathlib import Path
d, out = Path(sys.argv[1]), sys.argv[2]
tsvs = sorted(d.glob("tiles*.tsv")); hdr = open(tsvs[0]).readline()
S, ov = int(hdr.split("side ")[1].split(",")[0]), int(hdr.split("overlap ")[1].split(",")[0])
cn = [int(v) for v in hdr.split("crop ")[1].split(",")[0].rstrip(")\n").split()]
H = S // 2
def load(path):
    b = open(path, "rb").read(); n = H ** 3
    phi = np.frombuffer(b, np.float32, n).reshape(H, H, H)
    bp = np.frombuffer(b, np.uint8, n, 4 * n).reshape(H, H, H).astype(np.float32) / 255.0
    fg = np.frombuffer(b, np.uint8, n, 5 * n).reshape(H, H, H) > 0
    return phi.copy(), bp, fg
iv._load_phase_tile = load
rows = np.concatenate([np.loadtxt(t, dtype=np.int64, ndmin=2) for t in tsvs])
specs = [iv.TileSpec(idx=int(r[0]), grid_zyx=tuple(int(v) for v in r[1:4]), origin_zyx=tuple(int(v) for v in r[4:7]), valid_shape_zyx=(S, S, S)) for r in rows]
auto = len(sys.argv) > 3 and sys.argv[3] == "auto"   # villa's Helmholtz umbilicus and branch cut (the curve -> OUT.umb)
sync = iv.run_stage2_phase_sync(specs, d, side=S, overlap=ov, umbilicus_yx=None if auto else (-1e6, -1e6), sync_workers=1)
if auto and sync.get("umbilicus_curve"):
    with open(out + ".umb", "w") as f:
        for z, y, x in sync["umbilicus_curve"]: f.write(f"{z:.2f} {y:.2f} {x:.2f}\n")
on = [(v + 1) // 2 for v in cn]
num = np.zeros(on, np.float64); den = np.zeros(on, np.float64); fgm = np.zeros(on, bool)
tap = _raised_cosine_taper_3d((H, H, H), margin=max(1, ov // 2)) + 1e-4
for sp in specs:
    phi, _, fg = load(d / f"t{sp.idx:07d}.bin")
    s = sync["signs"][str(sp.idx)]; off = sync["offsets"][str(sp.idx)] + sync["c_global"]
    o = [v // 2 for v in sp.origin_zyx]; sl = tuple(slice(o[a], o[a] + H) for a in range(3))
    w = tap
    if auto and sync.get("umbilicus_curve"):
        bm = iv._branch_cut_side_mask(o, (H, H, H), sync["umbilicus_curve"], 0.0, coord_scale=0.5)
        if bm is not None: w = tap * bm.astype(np.float32)
    num[sl] += w * (s * phi + off); den[sl] += w; fgm[sl] |= fg
res = np.where(fgm & (den > 0), num / np.maximum(den, 1e-30), np.nan).astype(np.float32)
res.tofile(out)
with open(out + ".tsv", "w") as f:
    for sp in specs: f.write(f"{sp.idx}\t{sync['signs'][str(sp.idx)]}\t{sync['offsets'][str(sp.idx)] + sync['c_global']:.6f}\n")
print("syncref:", {k: v for k, v in sync.items() if k.endswith("stats") or k in ("c_global", "circ_R")})
